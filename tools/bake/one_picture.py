"""Puts the pictures of several sets of a street kit into one, so that the page can draw their models together (whatever shares a picture is one call when it is further off, see Placer in src/render/kits.js):
one_picture.py assets/models/kit_street_balat.glb [out=other.glb]
No model changes, only the place of its picture. ONE: for every look the common pictures, set → upper left corner. Run it once after the last graft.py; a set that is baked again later comes back with a picture of its own."""
import io, json, os, struct, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graft import read, graft

ONE = dict(
    balat=dict(things=dict(lights=(0, 0), market=(1024, 0), goods=(2048, 0)), wheels=dict(cars=(0, 0), cycles=(0, 2048), vans=(1024, 0), minibus=(1024, 1536))),
    istanbul=dict(things=dict(lights=(0, 0), goods=(0, 1024), market=(0, 2048)), wheels=dict(cars=(0, 0), cycles=(0, 2048), minibus=(1024, 0), tram=(1024, 1536))),
    mardin=dict(things=dict(market=(0, 0), goods=(0, 1536), lights=(0, 2560)), wheels=dict(vans=(0, 0), cars=(0, 1536), cycles=(0, 2560))),
    liman=dict(things=dict(vans=(0, 0), market=(0, 1536), trucks=(1024, 0), lights=(1024, 1024), corner=(1536, 1024), goods=(1024, 1536), cycles=(1536, 1536))),
)


# the same for the kit of the harbour itself: only pictures that fill a rectangle together, so that no point of memory is added
HARBOUR = dict(boxes=dict(container_20_set=(0, 0), container_40=(0, 1024), container_open=(1536, 0), container_ramp=(1536, 1024)), things=dict(bollard_set=(0, 0), forklift_set=(1536, 0)))

# the Black Sea coast: the wooden houses in one picture (3072 x 3072), small houses in one, huts and mill in one; everything that stands in a yard, the people, the sacks, the lorry and the wet stones in one.
# Run after every new bake of these two kits (quality 88 and 84); tools/bake/graft.py leaves out what no trail puts anywhere (side_roof_12, loading_dock_9, hill_village_far; tea_row_curve, tea_row_curve_far, tea_wall, hazel_bush, ivy_rocks)
COAST = dict(kit_karadeniz=dict(houses=dict(konak_a=(0, 0), konak_b=(1536, 0), konak_c=(0, 1536), konak_d=(1536, 1536)), small=dict(serender=(0, 0), tea_station=(0, 1024), tea_house=(0, 2048)), stone=dict(huts=(0, 0), mill=(1536, 0))),
             kit_karadeniz_green=dict(things=dict(yard=(0, 0), people=(1536, 0), sacks=(0, 1536), pickup=(1536, 1536), wet=(2560, 1536))))


def join(path, out, plan, quality=92, pre='BK_street_'):
    J, B = read(path); B = bytearray(B); names = [m['name'] for m in J['materials']]; done = {}

    def picture(i):
        t = J['textures'][J['materials'][i]['pbrMetallicRoughness']['baseColorTexture']['index']]['extensions']['EXT_texture_webp']['source']; v = J['bufferViews'][J['images'][t]['bufferView']]; o = v.get('byteOffset', 0); return t, Image.open(io.BytesIO(bytes(B[o:o + v['byteLength']])))
    for new, sets in plan.items():
        L = [(names.index(pre + s), at) for s, at in sets.items() if pre + s in names]
        if len(L) < 2: continue
        P = [(i, at, *picture(i)) for i, at in L]; W, H = max(at[0] + p.width for _, at, _, p in P), max(at[1] + p.height for _, at, _, p in P); A = any(p.mode == 'RGBA' for *_, p in P); big = np.zeros((H, W, 4 if A else 3), np.uint8); big[..., 3:] = 255; used = np.zeros((H, W), bool)
        for i, (x, y), _, p in P:
            q = np.asarray(p.convert('RGBA' if A else 'RGB')); s = (slice(y, y + p.height), slice(x, x + p.width)); assert not used[s].any(), (new, names[i], 'lies on another one'); used[s] = True; big[s] = q
            for m in J['meshes']:
                for pr in m['primitives']:
                    if pr['material'] != i: continue
                    k = pr['attributes']['TEXCOORD_0']; assert done.get(k, i) == i, 'two pictures share their places'
                    if k in done: continue
                    done[k] = i; a = J['accessors'][k]; v = J['bufferViews'][a['bufferView']]; assert a['componentType'] == 5123 and a.get('normalized') and a['type'] == 'VEC2'; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); st = v.get('byteStride', 4)
                    uv = np.ndarray((a['count'], 2), '<u2', B, o, (st, 2)); f = uv / 65535.0 * (p.width, p.height) + (x, y); uv[:] = np.round(f / (W, H) * 65535); a.pop('min', None); a.pop('max', None)
        f = io.BytesIO(); Image.fromarray(big).save(f, 'WEBP', quality=quality, method=6, exact=True); d = f.getvalue(); old = sum(J['bufferViews'][J['images'][t]['bufferView']]['byteLength'] for _, _, t, _ in P)
        while len(B) % 4: B.append(0)
        J['bufferViews'].append(dict(buffer=0, byteOffset=len(B), byteLength=len(d))); B.extend(d); J['images'][P[0][2]] = {**J['images'][P[0][2]], 'bufferView': len(J['bufferViews']) - 1, 'name': pre[3:] + new}; J['materials'][P[0][0]]['name'] = pre + new
        for m in J['meshes']:
            for pr in m['primitives']:
                if pr['material'] in [i for i, _ in L]: pr['material'] = P[0][0]
        print(f"  {new}: {', '.join(names[i][len(pre):] for i, _ in L)} → {W} × {H}, {(~used).mean() * 100:.0f} % empty, {old / 1024:.0f} → {len(d) / 1024:.0f} KB")
    J['buffers'] = [dict(byteLength=len(B))]
    while len(B) % 4: B.append(0)
    js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); tmp = out + '.one'
    with open(tmp, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(B)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(B), b'BIN\0') + bytes(B))
    a = os.path.getsize(path); graft(tmp, [], out); os.remove(tmp); print(f'{path}: {a / 1e6:.2f} → {os.path.getsize(out) / 1e6:.2f} MB')


if __name__ == '__main__': o = [a[4:] for a in sys.argv[1:] if a.startswith('out=')]; f = [a for a in sys.argv[1:] if '=' not in a][0]; q = ([int(a[8:]) for a in sys.argv[1:] if a.startswith('quality=')] or [92])[0]; k = os.path.basename(f).split('.')[0]; join(f, o[0] if o else f, COAST[k], q, f'BK_{k[4:]}_') if k in COAST else join(f, o[0] if o else f, HARBOUR, q, 'BK_') if 'street' not in f else join(f, o[0] if o else f, ONE.get(os.path.basename(f)[11:].split('.')[0].split('_')[0], {}), q)
