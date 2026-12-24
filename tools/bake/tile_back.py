"""A set of a street kit that was baked again goes back to its place in the common picture of its kit (one_picture.py), so that neither a picture nor a draw call is added:
tile_back.py assets/models/kit_street_balat.glb part.glb [out=other.glb] [quality=90]
part.glb: only sets that already have a place there (bash tools/make.sh kit street_balat market). Models with the same name are replaced, everything else keeps its shape and its place in the picture."""
import io, json, os, struct, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graft import read, graft
from one_picture import ONE

PRE = 'BK_street_'


def write(path, J, B):
    B = bytearray(B) + b'\0' * (-len(B) % 4); J['buffers'] = [dict(byteLength=len(B))]; js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(B)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(B), b'BIN\0') + bytes(B))


def picture(J, B, i):
    """→ number of the picture of material i, the picture itself"""
    t = J['textures'][J['materials'][i]['pbrMetallicRoughness']['baseColorTexture']['index']]['extensions']['EXT_texture_webp']['source']; v = J['bufferViews'][J['images'][t]['bufferView']]; o = v.get('byteOffset', 0); return t, Image.open(io.BytesIO(bytes(B[o:o + v['byteLength']])))


def back(kit, part, out, quality=90):
    look = os.path.basename(kit).split('.')[0][len('kit_street_'):]; J, B = read(kit); Q, D = read(part); D = bytearray(D); old = {m['name']: i for i, m in enumerate(J['materials'])}; done = set()
    for i, m in enumerate(Q['materials']):
        s = m['name'][len(PRE):]; new, at = next((n, S[s]) for n, S in ONE[look].items() if s in S); t, p = picture(Q, D, i); big = picture(J, B, old[PRE + new])[1].convert('RGB'); W, H = big.size; assert at[0] + p.width <= W and at[1] + p.height <= H, (s, 'is larger than its place'); big.paste(p.convert('RGB'), at)
        for g in Q['meshes']:
            for r in g['primitives']:
                k = r['attributes']['TEXCOORD_0']
                if r['material'] != i or k in done: continue
                done.add(k); a = Q['accessors'][k]; v = Q['bufferViews'][a['bufferView']]; assert a['componentType'] == 5123 and a.get('normalized') and a['type'] == 'VEC2'; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); uv = np.ndarray((a['count'], 2), '<u2', D, o, (v.get('byteStride', 4), 2)); f = uv / 65535.0 * p.size + at; uv[:] = np.round(f / (W, H) * 65535); a.pop('min', None); a.pop('max', None)
        f = io.BytesIO(); big.save(f, 'WEBP', quality=quality, method=6); d = f.getvalue(); D += b'\0' * (-len(D) % 4); Q['bufferViews'].append(dict(buffer=0, byteOffset=len(D), byteLength=len(d))); D += d; Q['images'][t] = {**Q['images'][t], 'bufferView': len(Q['bufferViews']) - 1, 'name': 'street_' + new}; m['name'] = PRE + new + '+'; print(f'  {s} back in {new} at {at}: picture {W} × {H}, {len(d) / 1024:.0f} KB')
    tmp = out + '.part'; write(tmp, Q, D); graft(kit, [tmp], out + '.two'); os.remove(tmp); J, B = read(out + '.two'); names = [m['name'] for m in J['materials']]
    for i, n in enumerate(names):
        if not n.endswith('+'): continue
        j = names.index(n[:-1]) if n[:-1] in names else i; J['materials'][i]['name'] = n[:-1]
        for g in J['meshes']:
            for r in g['primitives']: r['material'] = i if r['material'] == j else r['material']
    write(out + '.two', J, B); a = os.path.getsize(kit); graft(out + '.two', [], out); os.remove(out + '.two'); print(f'{kit}: {a} → {os.path.getsize(out)} bytes')


if __name__ == '__main__': o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); f = [a for a in sys.argv[1:] if '=' not in a]; back(f[0], f[1], o.get('out', f[0]), int(o.get('quality', 90)))
