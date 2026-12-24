"""Doubled faces no longer flicker: where two faces of a finished kit lie in one plane, look the same way and show different pictures (flicker.py), the smaller patch is lifted by a millimetre, so that it always lies on top.
Only positions change, in place: lists, pictures, sizes and the numbers of all points stay, so skin.bin and trim.bin still fit (simple.bin has to be made again).
  python tools/bake/unfight.py kit_liman [kit_…] [models=a,b] [min=6: smallest weight, area in cm² × difference] [lift=1.0 mm] [near=0.4 mm] [n=60000] [out=folder] [dry=1]
near=3 lift=5: also faces up to 3 mm in front of each other (a letter board on its frame), which flicker from 40 m on: the front one is moved until there are 5 mm between them.
What lies in one plane with something at least three times as bright and is nearly black itself was covered while the light was computed (the lap of a tin sheet): it goes behind instead."""
import io, json, multiprocessing, os, struct, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')          # (one model per core)
import numpy as np
from PIL import Image
from fight import eyes, overlaps
from flicker import colour
from through import ROOT

K = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; C = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4); FULL = {'i1': 127, 'u1': 255, '<i2': 32767, '<u2': 65535}


class File:
    def __init__(s, path):
        b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; s.head = b[:12]; s.J = json.loads(b[20:20 + n]); s.D = bytearray(b[28 + n:28 + n + struct.unpack('<I', b[20 + n:24 + n])[0]]); s.pics = {}

    def raw(s, i):
        """The numbers of a list as they stand in the file (a view: what is written into it is written into the file), and what one step is worth"""
        a = s.J['accessors'][i]; v = s.J['bufferViews'][a['bufferView']]; t = K[a['componentType']]; c = C[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride') or np.dtype(t).itemsize * c
        return np.ndarray((a['count'], c), t, s.D, o, (st, np.dtype(t).itemsize)), (1 / FULL[t] if a.get('normalized') else 1.0)

    def pic(s, m):
        t = m.get('pbrMetallicRoughness', {}).get('baseColorTexture') or m.get('emissiveTexture')
        if t is None: return None
        T = s.J['textures'][t['index']]; i = T.get('source', T.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))
        if i not in s.pics: v = s.J['bufferViews'][s.J['images'][i]['bufferView']]; o = v.get('byteOffset', 0); im = Image.open(io.BytesIO(bytes(s.D[o:o + v['byteLength']]))).convert('RGB'); s.pics[i] = np.asarray(im.resize((im.width // 2, im.height // 2), Image.BOX), np.float32) / 255
        x = t.get('extensions', {}).get('KHR_texture_transform', {}); return s.pics[i], np.array(x.get('offset', (0, 0)), float), np.array(x.get('scale', (1, 1)), float)

    def models(s):
        """model → [(4×4 into the world, list of positions, corners (n, 3), uv (n, 3, 2), picture)], only what is solid"""
        out = {}

        def walk(i, M, top):
            d = s.J['nodes'][i]; q = np.eye(4)
            if 'matrix' in d: q = np.array(d['matrix'], float).reshape(4, 4).T
            else: x, y, z, w = d.get('rotation', (0, 0, 0, 1)); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); q[:3, :3] = R * np.array(d.get('scale', (1, 1, 1))); q[:3, 3] = d.get('translation', (0, 0, 0))
            M = M @ q; top = top or d.get('name')
            for p in s.J['meshes'][d['mesh']]['primitives'] if 'mesh' in d else ():
                m = s.J['materials'][p['material']] if 'material' in p else {}; g = s.pic(m)
                if g is None or m.get('doubleSided') or m.get('alphaMode', 'OPAQUE') != 'OPAQUE' or 'TEXCOORD_0' not in p['attributes']: continue
                I = s.raw(p['indices'])[0].ravel().reshape(-1, 3).astype(np.int64); u, f = s.raw(p['attributes']['TEXCOORD_0']); out.setdefault(top, []).append((M, p['attributes']['POSITION'], I, u[I].astype(np.float64) * f * g[2] + g[1], g[0]))
            for c in d.get('children', ()): walk(c, M, top)
        for i in s.J['scenes'][s.J.get('scene', 0)]['nodes']: walk(i, np.eye(4), None)
        return out

    def save(s, path):
        for m in s.J['meshes']:          # (the box of a list belongs to it: three.js reads it instead of the points)
            for p in m['primitives']:
                i = p['attributes']['POSITION']; r = s.raw(i)[0]; a = s.J['accessors'][i]; a['min'], a['max'] = ([v.item() for v in f(0)] for f in (r.min, r.max))
        j = json.dumps(s.J, separators=(',', ':'), ensure_ascii=False).encode(); j += b' ' * (-len(j) % 4); d = bytes(s.D); b = struct.pack('<I', len(j)) + b'JSON' + j + struct.pack('<I', len(d)) + b'BIN\0' + d; open(path, 'wb').write(s.head[:8] + struct.pack('<I', 12 + len(b)) + b)


AX = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)          # a direction in the axes of the bakery (z up) @ AX → axes of the file: (x, z, -y)


NEAR = .0004


def lift(F, name, parts, seen, least, step, n, seed=1):
    """One round: → (weight found, patches lifted)"""
    V, I0, T, U, W, at = [], [], [], [], [], 0
    for k, (M, pa, I, uv, g) in enumerate(parts): r, f = F.raw(pa); P = (r.astype(np.float64) * f) @ M[:3, :3].T + M[:3, 3]; P = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1); V.append(P); I0.append(I + at); T.append(P[I]); U.append(uv); W.append(np.full(len(I), k)); at += len(P)
    base = np.cumsum([0] + [len(v) for v in V]); V, I0, T, U, W = (np.concatenate(q) for q in (V, I0, T, U, W)); ok = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2 > 1e-7; I0, T, U, W = I0[ok], T[ok], U[ok], W[ok]; x, w, N, a, b = overlaps(T, NEAR, n, seed)
    if not len(x): return 0, 0
    E = eyes(seen, name, T); eye = E[np.linalg.norm(E - x.mean(0), axis=1).argsort()[:24]]; v = ((eye[:, None] - x[None]) * N[a][None]).sum(2).max(0) > .05; x, a, b = x[v], a[v], b[v]; g = [p[4] for p in parts]; ca, cb = colour(x, T[a], U[a], g, W[a]), colour(x, T[b], U[b], g, W[b]); s = np.abs(ca - cb).mean(1) * w * 1e4 / 2; lum = {}          # (lum: how bright both are where they touch, and how many places)
    if s.sum() < least: return s.sum(), 0
    # patches: faces in one plane that hang together
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2; d = (N * T[:, 0]).sum(1); up = np.arange(len(T)); at_ = {}

    def top(i):
        while up[i] != i: up[i] = up[up[i]]; i = up[i]
        return i
    for i, c in enumerate(I0):
        for j in c: at_.setdefault(j, []).append(i)
    for L in at_.values():
        for i in L[1:]:
            for o in L:
                if o == i: break
                if N[i] @ N[o] > .9995 and abs(N[o] @ T[i, 0] - d[o]) < .0004 and abs(N[o] @ T[i, 1] - d[o]) < .0004 and abs(N[o] @ T[i, 2] - d[o]) < .0004: up[top(i)] = top(o); break
    P = np.array([top(i) for i in range(len(T))]); size = np.bincount(P, area, len(T)); pair = {}; front = {}; gap = ((x - T[b, 0]) * N[b]).sum(1)          # (gap: so far lies face a in front of face b)
    for i, j, q, h, p, r in zip(P[a], P[b], s, gap, ca.mean(1), cb.mean(1)):
        L = lum.setdefault((min(i, j), max(i, j)), [0., 0., 0]); L[int(i > j)] += p; L[int(i < j)] += r; L[2] += 1
        if i != j and abs(h) >= .0004: k = (j, i) if h > 0 else (i, j); front[k] = [front.get(k, (0, 0))[0] + q, max(front.get(k, (0, 0))[1], step / 1000 - abs(h))]; continue          # (the one behind, the one in front) → weight, way to go
        if i != j: k = (i, j) if (size[i], i) > (size[j], j) else (j, i); pair[k] = pair.get(k, 0) + q          # (big one, small one)
    level = {}
    for (big, small), q in sorted(pair.items(), key=lambda e: -size[e[0][0]]):
        if q < .5: continue
        L = lum[min(big, small), max(big, small)]; m, o = L[int(small > big)] / L[2], L[int(small < big)] / L[2]
        if m < .10 and m < .33 * o: level[small] = -1; continue          # (covered while baking: behind)
        level[small] = max(level.get(small, 0), min(max(level.get(big, 0), 0) + 1, 4))
    far = {p: l * step / 1000 for p, l in level.items()}
    for (_, p), (q, way) in front.items():
        if q >= .5 and way > .0002: far[p] = max(far.get(p, 0), way)
    done = 0
    for p, l in far.items():
        t = np.nonzero(P == p)[0]; n_ = (N[t] * area[t, None]).sum(0); n_ /= np.linalg.norm(n_); pts = np.unique(I0[t])
        for k, (M, pa, *_ ) in enumerate(parts):
            q = pts[(pts >= base[k]) & (pts < base[k + 1])] - base[k]
            if not len(q): continue
            r, f = F.raw(pa); move = np.linalg.solve(M[:3, :3], (n_[None] @ AX).ravel() * l) / f; c = np.dtype(r.dtype)
            if c.kind != 'f':          # whole steps: at least one along the main axis, never beyond the range of the file
                m = np.abs(move).argmax(); move = move * max(1, 1 / max(abs(move[m]), 1e-9)); e = np.iinfo(c); r[q] = np.clip(np.round(r[q].astype(np.float64) + move), e.min, e.max).astype(c)
            else: r[q] = (r[q] + move).astype(c)
        done += 1
    return s.sum(), done


def work(m):
    """All rounds for one model, on a core of its own → what to say, patches lifted, the new lists of positions"""
    F, parts, seen, least, step, n = JOB[0], JOB[1][m], *JOB[2:]; tell = []; sum_ = 0
    for turn in range(4):
        s, d = lift(F, m, parts, seen, least, step, n, turn + 1); tell.append(f'{s:.0f}' + (f' ({d})' if d else '')); sum_ += d
        if not d: break
    return m, tell, sum_, [(p[1], np.array(F.raw(p[1])[0])) for p in parts] if sum_ else []


def main():
    global JOB, NEAR
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); NEAR = float(o.get('near', .4)) / 1000; names = [a for a in sys.argv[1:] if '=' not in a]; seen = json.load(open(os.path.join(ROOT, 'tools/bake/seen.json')))['models']; only = set(filter(None, o.get('models', '').split(',')))
    for k in names:
        path = os.path.join(ROOT, 'assets/models', k + '.glb'); F = File(path); t0 = time.time(); any_ = 0; M = F.models(); JOB = (F, M, seen, float(o.get('min', 6)), float(o.get('lift', 1.0)), int(o.get('n', 60000)))
        with multiprocessing.get_context('fork').Pool(int(o.get('cores', os.cpu_count()))) as P:
            for m, tell, d, L in P.imap_unordered(work, [m for m in M if not only or m in only]):
                any_ += d
                for i, r in L: F.raw(i)[0][:] = r
                if len(tell) > 1: print(f'  {m}: weight {" → ".join(tell)}', flush=True)
        if any_ and not o.get('dry'): F.save(os.path.join(o.get('out', os.path.dirname(path)), k + '.glb'))
        print(f'{k}: {any_} patches lifted, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__': main()
