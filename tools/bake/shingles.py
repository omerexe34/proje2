"""Afar the page leaves out every small loose piece of a model (kits.js, third()), so all the split shingles on the roofs of the mountain's gates: only the dark board below them was left, the roof was black from 40 m on
and turned to wood when one came near. So the board gets the picture of a shingle, a little darker than they are on average: near it only shows in gaps a few millimetres wide, afar it is the roof.
  python tools/bake/shingles.py assets/models/kit_uludag.glb [out=other.glb]          (after each bake of the gates: kit uludag gates)
Points, triangles and pictures stay as they are."""
import io, json, os, struct, sys
import numpy as np
from PIL import Image

K = {5123: '<u2', 5125: '<u4', 5122: '<i2', 5120: 'i1', 5126: '<f4'}; FULL = {'<i2': 32767, 'i1': 127, '<u2': 65535}
path = sys.argv[1]; out = ([a[4:] for a in sys.argv[2:] if a.startswith('out=')] or [path])[0]; b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); D = bytearray(b[28 + n:])


def raw(i):
    a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(K[a['componentType']]); c = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[a['type']]; return np.ndarray((a['count'], c), t, D, v.get('byteOffset', 0) + a.get('byteOffset', 0), (v.get('byteStride') or t.itemsize * c, t.itemsize)), 1 / FULL[K[a['componentType']]] if a.get('normalized') else 1.0


def picture(p): t = J['textures'][J['materials'][p['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]; v = J['bufferViews'][J['images'][t.get('source', t.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))]['bufferView']]; o = v.get('byteOffset', 0); return np.asarray(Image.open(io.BytesIO(bytes(D[o:o + v['byteLength']]))).convert('RGB')).astype(float)


for i in J['scenes'][0]['nodes']:
    d = J['nodes'][i]
    if d.get('extras', {}).get('kind') != 'gate': continue
    p = J['meshes'][d['mesh']]['primitives'][0]; P, f = raw(p['attributes']['POSITION']); P = P * f * np.array(d.get('scale', (1, 1, 1))) + np.array(d.get('translation', (0, 0, 0))); U, fu = raw(p['attributes']['TEXCOORD_0']); T = raw(p['indices'])[0].reshape(-1, 3).astype(int); C = P[T]
    N = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0]); area = np.linalg.norm(N, axis=1) / 2; N /= 2 * area[:, None] + 1e-12; roof = (np.abs(N[:, 0]) > .3) & (N[:, 1] > .6) & (np.abs(N[:, 2]) < .2) & (C[:, :, 1].min(1) > 3)          # (the way is x, up is y)
    # box: the middle of the picture of each shingle, beside it lie other pieces
    board = roof & (area > 1); one = roof & (area > .006) & (area < .05); A = picture(p); size = np.array([A.shape[1], A.shape[0]]); q = U[T[one]] * fu * size; box = np.concatenate([q.min(1), q.max(1)], 1).round().astype(int)
    box = np.array([[x0 + .3 * (x1 - x0), y0 + .3 * (y1 - y0), x1 - .3 * (x1 - x0), y1 - .3 * (y1 - y0)] for x0, y0, x1, y1 in box if x1 - x0 > 26 and y1 - y0 > 26]).round().astype(int); S = [A[y0:y1, x0:x1].reshape(-1, 3) for x0, y0, x1, y1 in box]; mean = np.array([s.mean(0) for s in S]); aim = .86 * mean.mean(0); low = np.array([s.mean(1).min() for s in S]); k = int(np.argmin(np.abs(mean - aim).sum(1) + 2 * np.maximum(0, .72 * aim.mean() - low))); x0, y0, x1, y1 = box[k]
    v = np.unique(T[board]); assert board.sum() == 4 and not np.isin(T[~board], v).any(), d['name']
    for back in (False, True):                                                       # each side of the roof: along the ridge the longer side of the picture
        w = np.unique(T[board & ((N[:, 0] > 0) == back)]); z, y = P[w, 2], P[w, 1]; s = (z - z.min()) / np.ptp(z); t = (y - y.min()) / np.ptp(y); U[w] = np.round(np.column_stack([x0 + (x1 - x0) * s, y1 - (y1 - y0) * t]) / size / fu).astype(U.dtype)
    x0, y0 = np.floor(U[v].min(0) * fu * size).astype(int); x1, y1 = np.ceil(U[v].max(0) * fu * size).astype(int); col = A[y0:y1 + 1, x0:x1 + 1].mean((0, 2)); assert col.min() > .7 * col.mean(), f'something dark in the picture of the board: {col.round()}'
    print(f"  {d['name']}: board below {int(one.sum())} triangles of shingles, colour {mean[k].round().astype(int).tolist()} (shingles {mean.mean(0).round().astype(int).tolist()}), darkest point {A[y0:y1 + 1, x0:x1 + 1].mean(2).min():.0f}")
j = json.dumps(J, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
open(out + '.tmp', 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(D)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(D), b'BIN\0') + bytes(D)); os.replace(out + '.tmp', out)
