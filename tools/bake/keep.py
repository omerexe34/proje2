"""Small parts that must not get lost in the simpler shapes of a model afar: the lamps of a car were gone from 14 m on, its front was a black bar without eyes.
  python tools/bake/keep.py assets/models/kit_street_istanbul.glb [car_saloon=0.115@0.605,0.715 …: else the cars below] [out=other.glb]
name=radius@across,height: all triangles that lie at the front of the car (the first 0.35 m of its length) inside this circle, on both sides, go to the end of the list of triangles and are counted in extras['bars']:
the page leaves the last `bars` triangles as they are (kits.js, simpler()). Points, pictures and all other models stay as they are, so skin.bin and trim.bin still fit; simple.bin has to be made again."""
import json, os, struct, sys
import numpy as np

K = {5123: '<u2', 5125: '<u4', 5122: '<i2', 5120: 'i1', 5126: '<f4'}; FULL = {'<i2': 32767, 'i1': 127}
CARS = dict(car_saloon='0.115@0.605,0.715', car_taxi='0.115@0.605,0.715', car_city='0.115@0.42,0.69', car_old='0.12@0.58,0.755')          # (their lamps, kit_street_autos.py)
o = [a[4:] for a in sys.argv[1:] if a.startswith('out=')]; path = sys.argv[1]; want = dict(a.split('=', 1) for a in sys.argv[2:] if '=' in a and not a.startswith('out=')) or CARS
b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); D = bytearray(b[28 + n:])


def raw(i):
    a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(K[a['componentType']]); c = {'SCALAR': 1, 'VEC3': 3}[a['type']]; return np.ndarray((a['count'], c), t, D, v.get('byteOffset', 0) + a.get('byteOffset', 0), (v.get('byteStride') or t.itemsize * c, t.itemsize)), 1 / FULL[K[a['componentType']]] if a.get('normalized') else 1.0


for i in J['scenes'][0]['nodes']:
    d = J['nodes'][i]
    if d['name'] not in want: continue
    r, at = want[d['name']].split('@'); r = float(r); y, z = (float(q) for q in at.split(',')); p = J['meshes'][d['mesh']]['primitives'][0]; P, f = raw(p['attributes']['POSITION']); P = P * f * np.array(d.get('scale', (1, 1, 1))) + np.array(d.get('translation', (0, 0, 0))); I, _ = raw(p['indices']); T = I.reshape(-1, 3).copy(); C = P[T]
    m = ((C[:, :, 0] < P[:, 0].min() + 0.42) & (np.hypot(np.abs(C[:, :, 2]) - abs(y), C[:, :, 1] - z) < r)).all(1); N = np.cross(C[:, 1] - C[:, 0], C[:, 2] - C[:, 0]); m &= N[:, 0] < 0          # (what looks forward)
    I[:] = np.concatenate([T[~m], T[m]]).reshape(-1, 1); d.setdefault('extras', {})['bars'] = int(m.sum()); print(f"  {d['name']}: {len(T)} triangles, {int(m.sum())} of them stay afar")
j = json.dumps(J, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4); out = o[0] if o else path
open(out + '.tmp', 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(j) + len(D)) + struct.pack('<I4s', len(j), b'JSON') + j + struct.pack('<I4s', len(D), b'BIN\0') + bytes(D)); os.replace(out + '.tmp', out); print(f'{out}: {len(b) / 1e6:.2f} → {os.path.getsize(out) / 1e6:.2f} MB')
