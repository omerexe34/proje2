"""Which of the doubled faces of a finished kit (see fight.py) really flicker: two faces in one plane do no harm when both show the same
colour, they flicker when their baked pictures differ. Weight = area in cm² × difference of the two pictures (0…1).
flicker.py kit_balat [models=a,b] [min=40] [top=6] [n=24000]      min: smallest weight that is told"""
import io, json, os, struct, sys, time
import numpy as np
from PIL import Image
from fight import overlaps
from through import ROOT


def load(path):
    """GLB → {model: [(corners (n, 3, 3) in the axes of the bakery, uv (n, 3, 2), picture)]}, only what is solid"""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); D = b[28 + n:]; K = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; C = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4); pics = {}

    def acc(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(K[a['componentType']]); c = C[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); s = v.get('byteStride') or t.itemsize * c; r = np.ndarray((a['count'], c), t, D, o, (s, t.itemsize)).copy()
        return r.astype(np.float64) / {'i1': 127, 'u1': 255, '<i2': 32767, '<u2': 65535}[K[a['componentType']]] if a.get('normalized') else r

    def pic(m):
        t = (m.get('pbrMetallicRoughness', {}).get('baseColorTexture') or m.get('emissiveTexture'))
        if t is None: return None
        T = J['textures'][t['index']]; i = T.get('source', T.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))
        if i not in pics: v = J['bufferViews'][J['images'][i]['bufferView']]; o = v.get('byteOffset', 0); im = Image.open(io.BytesIO(D[o:o + v['byteLength']])).convert('RGB'); pics[i] = np.asarray(im.resize((im.width // 2, im.height // 2), Image.BOX), np.float32) / 255          # (half size: what one sees from a few metres away)
        x = t.get('extensions', {}).get('KHR_texture_transform', {}); return pics[i], np.array(x.get('offset', (0, 0)), float), np.array(x.get('scale', (1, 1)), float)
    out = {}

    def walk(i, M, top):
        d = J['nodes'][i]; q = np.eye(4)
        if 'matrix' in d: q = np.array(d['matrix'], float).reshape(4, 4).T
        else: x, y, z, w = d.get('rotation', (0, 0, 0, 1)); R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]); q[:3, :3] = R * np.array(d.get('scale', (1, 1, 1))); q[:3, 3] = d.get('translation', (0, 0, 0))
        M = M @ q; top = top or d.get('name')
        for p in J['meshes'][d['mesh']]['primitives'] if 'mesh' in d else ():
            m = J['materials'][p['material']] if 'material' in p else {}; g = pic(m)
            if g is None or m.get('doubleSided') or m.get('alphaMode', 'OPAQUE') != 'OPAQUE' or 'TEXCOORD_0' not in p['attributes']: continue
            V = acc(p['attributes']['POSITION']).astype(np.float64) @ M[:3, :3].T + M[:3, 3]; I = acc(p['indices']).ravel().reshape(-1, 3); T = V[I]; U = acc(p['attributes']['TEXCOORD_0']).astype(np.float64)[I] * g[2] + g[1]; out.setdefault(top, []).append((np.stack([T[..., 0], -T[..., 2], T[..., 1]], -1), U, g[0]))
        for c in d.get('children', ()): walk(c, M, top)
    for i in J['scenes'][J.get('scene', 0)]['nodes']: walk(i, np.eye(4), None)
    return out


def colour(P, T, U, pics, which):
    """Baked colour at points P on faces T with corners U in the picture."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]; e, f, q = b - a, c - a, P - a; ee, ef, ff, qe, qf = ((x * y).sum(1) for x, y in ((e, e), (e, f), (f, f), (q, e), (q, f))); D = ee * ff - ef * ef + 1e-14; u, v = (ff * qe - ef * qf) / D, (ee * qf - ef * qe) / D; t = U[:, 0] + u[:, None] * (U[:, 1] - U[:, 0]) + v[:, None] * (U[:, 2] - U[:, 0]); out = np.zeros((len(P), 3), np.float32)
    for i, g in enumerate(pics): j = np.nonzero(which == i)[0]; h, w = g.shape[:2]; out[j] = g[np.clip((t[j, 1] * h).astype(int), 0, h - 1), np.clip((t[j, 0] * w).astype(int), 0, w - 1)]
    return out


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); names = [a for a in sys.argv[1:] if '=' not in a]; seen = json.load(open(os.path.join(ROOT, 'tools/bake/seen.json')))['models']; only = set(filter(None, o.get('models', '').split(','))); least = float(o.get('min', 40)); top = int(o.get('top', 6)); n = int(o.get('n', 24000))
    for k in names:
        t0 = time.time(); L = []; R = load(os.path.join(ROOT, 'assets/models', k + '.glb'))
        for m, parts in R.items():
            if m not in seen or only and m not in only: continue
            T = np.concatenate([p[0] for p in parts]); U = np.concatenate([p[1] for p in parts]); W = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)]); ok = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2 > 1e-7; T, U, W = T[ok], U[ok], W[ok]; x, w, N, a, b = overlaps(T, .0004, n)
            if not len(x): continue
            E = np.asarray(seen[m], float); eye = E[np.linalg.norm(E - x.mean(0), axis=1).argsort()[:24]]; v = ((eye[:, None] - x[None]) * N[a][None]).sum(2).max(0) > .05; x, a, b = x[v], a[v], b[v]; g = [p[2] for p in parts]; diff = np.abs(colour(x, T[a], U[a], g, W[a]) - colour(x, T[b], U[b], g, W[b])).mean(1); s = diff * w * 1e4 / 2
            if s.sum() < least: continue
            key = np.column_stack([np.round(N[a], 1), np.round((N[a] * x).sum(1), 2)]); q, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); L.append((s.sum(), m, sorted(((s[inv == i].sum(), q[i], x[inv == i].min(0), x[inv == i].max(0), diff[inv == i].mean()) for i in range(len(q))), key=lambda e: -e[0])[:top]))
        L.sort(key=lambda e: -e[0]); print(f'{k}: {len(L)} models flicker, {time.time() - t0:.0f} s', flush=True)
        for s, m, G in L:
            print(f'  {m}: {s:.0f}')
            for z, q, lo, hi, df in G: print(f'      {z:5.0f}  looks {q[:3].tolist()}  {np.round(lo, 2).tolist()} … {np.round(hi, 2).tolist()}  difference {df:.2f}')


if __name__ == '__main__': main()
