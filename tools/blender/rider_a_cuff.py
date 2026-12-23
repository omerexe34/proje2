"""The end of a long sleeve follows the hand: python tools/blender/rider_a_cuff.py assets/models/rider_kaan.glb [share=0.6] [length=0.04]
The knitted cuff lies over the glove. When the wrist bends (No-Hander, Superman) a cuff that only follows the forearm stands off the glove like a loop. Here its last centimetres get a share of the hand bone,
most at the rim. Works in place on the numbers of the finished file; a second time it finds nothing to do. Repeat it whenever the jersey of a rider with long sleeves was made anew."""
import json, struct, sys
import numpy as np

path = sys.argv[1]; opt = dict(a.split('=') for a in sys.argv[2:]); SHARE = float(opt.get('share', 0.6)); LEN = float(opt.get('length', 0.04))
b = bytearray(open(path, 'rb').read()); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); o0 = 20 + n + 8
KIND = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; WIDE = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)

def view(k):
    """accessor -> array that writes through to the file"""
    a = J['accessors'][k]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(KIND[a['componentType']]).newbyteorder('<'); w = WIDE[a['type']]; o = o0 + v.get('byteOffset', 0) + a.get('byteOffset', 0); step = v.get('byteStride', w * t.itemsize)
    return np.ndarray((a['count'], w), t, buffer=memoryview(b), offset=o, strides=(step, t.itemsize)), a.get('normalized') and np.iinfo(KIND[a['componentType']]).max or 1

done = 0
for node in J['nodes']:
    if node.get('name') != 'Jersey' or 'skin' not in node: continue
    S = J['skins'][node['skin']]; names = [J['nodes'][i]['name'] for i in S['joints']]; ibm = view(S['inverseBindMatrices'])[0].reshape(-1, 4, 4).transpose(0, 2, 1); rest = {k: np.linalg.inv(ibm[i]) for i, k in enumerate(names)}
    for p in J['meshes'][node['mesh']]['primitives']:
        A = p['attributes']; P, k = view(A['POSITION']); P = P.astype(np.float64) / k; I = view(A['JOINTS_0'])[0]; W, full = view(A['WEIGHTS_0'])
        for s in 'RL':
            hand, arm = names.index('hand' + s), names.index('foreArm' + s); a, h = rest['foreArm' + s][:3, 3], rest['hand' + s][:3, 3]; d = (h - a) / np.linalg.norm(h - a); q = P - a; along = q @ d; off = np.linalg.norm(q - along[:, None] * d, axis=1); mine = (off < 0.075) & (along > 0.05) & (along < np.linalg.norm(h - a) + 0.08)
            if not mine.any(): continue
            rim = np.percentile(along[mine], 99.5); t = np.clip((along - (rim - LEN)) / LEN, 0, 1) * mine; t = SHARE * t * t * (3 - 2 * t); print(f'{node["name"]} {s}: rim {100 * (rim - np.linalg.norm(h - a)):.1f} cm behind the wrist, {int((t > 0.01).sum())} points')
            for i in np.nonzero(t > 0.01)[0]:
                w = {}
                for c in range(4): w[int(I[i, c])] = w.get(int(I[i, c]), 0) + float(W[i, c]) / full
                if w.get(hand, 0) >= t[i] - 0.02: continue
                rest_ = 1 - w.pop(hand, 0); w = {j: v / rest_ * (1 - t[i]) for j, v in w.items()}; w[hand] = t[i]; top = sorted(w.items(), key=lambda e: -e[1])[:4]; tot = sum(v for _, v in top); done += 1
                for c in range(4): I[i, c] = top[c][0] if c < len(top) else 0; W[i, c] = (top[c][1] / tot if c < len(top) else 0) * full if full == 1 else int(round((top[c][1] / tot if c < len(top) else 0) * full))
if done: open(path, 'wb').write(b)
print(path, f'{done} points changed')
