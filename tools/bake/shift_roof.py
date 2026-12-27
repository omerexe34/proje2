"""Roofs of containers whose left and right half show the same piece of picture: every rust stain had a mirror twin across the middle line. The right half (y > 0) gets the fields of the sheet in another order, so that
troughs, ridges and light still fit and no stain faces itself. Pictures stay byte for byte as they are, a few points and triangles are added.
  python tools/bake/shift_roof.py kit_liman container_20 container_20b container_40 container_ramp container_open [by=2: so many fields] [n=5: troughs in a field] [pitch=.209]"""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from through import ROOT
from unfight import File
CH = 2.59; T5 = {5121: 'u1', 5123: '<u2', 5125: '<u4'}


def at(P, U, F, p):
    """Texture coordinates of the point p (x, y) of the roof, by the face of F that it lies in"""
    best = (1e9, None)
    for f in F:
        a, b, c = P[f][:, :2]; M = np.array([b - a, c - a]).T; d = np.linalg.det(M)
        if abs(d) < 1e-9: continue
        w = np.linalg.solve(M, p - a); w = np.array([1 - w.sum(), *w]); out = max(0, -w.min())
        if out < best[0]: best = (out, w @ U[f])
    return best


def main():
    o = dict(a.split('=') for a in sys.argv[1:] if '=' in a); kit, *names = [a for a in sys.argv[1:] if '=' not in a]; by, n, pitch = int(o.get('by', 2)), int(o.get('n', 5)), float(o.get('pitch', .209)); path = os.path.join(ROOT, 'assets/models', kit + '.glb'); F = File(path); J = F.J; tail = {}
    for name in names:
        nd = next(d for d in J['nodes'] if d.get('name') == name); (p,) = J['meshes'][nd['mesh']]['primitives']; ((M, pa, *_),) = F.models()[name]; r, f = F.raw(pa); V = (r.astype(float) * f) @ M[:3, :3].T + M[:3, 3]; V = np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1); ua = p['attributes']['TEXCOORD_0']; t, g = F.raw(ua); U = t.astype(float) * g
        I = np.array(F.raw(p['indices'])[0]).reshape(-1, 3).astype(int); bars = nd.get('extras', {}).get('bars', 0); body, rest = I[:len(I) - bars], I[len(I) - bars:]; q = V[body]; up = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); area = np.linalg.norm(up, axis=1) / 2
        flat = (np.abs(q[:, :, 2] - CH) < .004).all(1) & (up[:, 2] > 0) & (area > .5) & ((q[:, :, 1] < .001).all(1) | (q[:, :, 1] > -.001).all(1)); left, right = body[flat & (q[:, :, 1].mean(1) < 0)], flat & (q[:, :, 1].mean(1) > 0); x0, x1 = V[left][:, :, 0].min(), V[left][:, :, 0].max(); L = x1 - x0 + .356; xc = (x0 + x1) / 2; e0 = L / 2 - .42; ye = V[body[right]][:, :, 1].max()
        # the two halves really use one picture
        k = body[right]; same = [at(V, U, left, V[k[i]].mean(0)[:2] * (1, -1)) for i in range(len(k))]; twin = max(np.abs(s[1] - U[k[i]].mean(0)).max() for i, s in enumerate(same))
        if twin > .003: print(name, 'halves differ, nothing to do', twin); continue
        N = int(2 * e0 / pitch + .1); c, m = N // n, N % n; go = [(0, x0, xc - e0), *[(((i + by) % c - i) * n * pitch, xc - e0 + i * n * pitch, xc - e0 + (i + 1) * n * pitch) for i in range(c)]]      # (shift, from, to): the plain end, whole fields, …
        if m: go.append(((by + 1 - c) * n * pitch, xc - e0 + c * n * pitch, xc - e0 + N * pitch))      # … the few troughs that are left over take the beginning of another field
        go.append((0, go[-1][2], x1)); P2, U2, I2 = [], [], []; base = len(V)
        for s, a, b in go:
            m = base + len(P2)
            for x, y in ((a, 0), (b, 0), (b, ye), (a, ye)): e = .0004; P2.append((x, y, CH)); w = at(V, U, left, np.array((min(max(x + s, x0), x1) + (e if x == a else -e), -min(max(y, e), ye - e)))); U2.append(w[1]); assert w[0] < .02, (name, w)
            I2 += [(m, m + 1, m + 2), (m, m + 2, m + 3)]
        new = np.concatenate([body[~right], np.array(I2), rest]); q = np.array(P2); q = np.stack([q[:, 0], q[:, 2], -q[:, 1]], 1); q = np.round((q - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T / f).astype(r.dtype); w = np.round(np.array(U2) / g).astype(t.dtype)
        P3 = np.concatenate([np.array(r), q]); U3 = np.concatenate([np.array(t), w]); st = lambda a, z: (np.concatenate([a, np.zeros((len(a), z), a.dtype)], 1) if z else a).tobytes(); tail[pa] = (st(P3, 1 if P3.dtype.itemsize == 2 else 0), len(P3)); tail[ua] = (st(U3, 0), len(U3)); tail[p['indices']] = (new.astype(T5[J['accessors'][p['indices']]['componentType']]).tobytes(), new.size)
        assert set(p['attributes']) == {'POSITION', 'TEXCOORD_0'}, p['attributes']; print(f"{name}: {right.sum()} faces of the right half → {len(I2)}, {len(go) - 2} fields, moved by {by}")
    # write: the changed lists take the place of the old ones
    B = {J['accessors'][k]['bufferView']: v for k, v in tail.items()}; assert len(B) == len(tail); out = bytearray()
    for i, v in enumerate(J['bufferViews']):
        a = v.get('byteOffset', 0); d = B[i][0] if i in B else bytes(F.D[a:a + v['byteLength']]); out += b'\0' * (-len(out) % 4); v['byteOffset'] = len(out); v['byteLength'] = len(d); out += d
    for k, (_, m) in tail.items(): J['accessors'][k]['count'] = m
    out += b'\0' * (-len(out) % 4); J['buffers'][0]['byteLength'] = len(out); js = json.dumps(J, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4); open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(out), 0x004E4942) + out); print(kit, os.path.getsize(path))


if __name__ == '__main__': main()
