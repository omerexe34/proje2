"""Puts newly baked models into a kit: graft.py assets/models/kit_liman.glb part.glb [part2.glb …] [out=other.glb] [drop=a,b,c] [only=a,b,c] [still=a,b] [names=1]
Models with the same name are replaced (with their picture), new ones are added at the end, everything else stays byte for byte as it is. drop: models that no trail uses any more are taken out (with their picture, when nobody else needs it). Says how triangles and sharpness changed.
only: nothing but these models stay (to hand on what one machine has finished). names: only prints the names of the models in the first file.
still: the few leaves of these models that sway stand still: without the list that says so (COLOR_0) every point takes 12 bytes instead of 16."""
import json, os, struct, sys


def read(p):
    b = open(p, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]


def tris(J, i): return sum(J['accessors'][q['indices']]['count'] // 3 for q in J['meshes'][J['nodes'][i]['mesh']]['primitives'])


def graft(old, parts, out, drop=(), still=()):
    S = [read(old)] + [read(p) for p in parts]; pick = {}; order = []
    for J, _ in S:
        for d in J['nodes']:
            if d.get('name') in still and 'mesh' in d: [p['attributes'].pop('COLOR_0', None) for p in J['meshes'][d['mesh']]['primitives']]
    for k, (J, _) in enumerate(S):
        for i in J['scenes'][0]['nodes']:
            n = J['nodes'][i]['name']
            if k and (n in pick) and pick[n][0] == 0: a, b = J['nodes'][i], S[0][0]['nodes'][pick[n][1]]; print(f"  {n}: {tris(S[0][0], pick[n][1])} → {tris(J, i)} triangles, {b.get('extras', {}).get('px')} → {a.get('extras', {}).get('px')} points per metre" + ''.join(f", {q} {b.get('extras', {}).get(q)} → {a.get('extras', {}).get(q)}" for q in sorted(set(a.get('extras', {})) | set(b.get('extras', {}))) if q != 'px' and a.get('extras', {}).get(q) != b.get('extras', {}).get(q)))
            elif n not in pick: order.append(n); k and print(f'  {n}: new, {tris(J, i)} triangles')
            pick[n] = (k, i)
    gone = [n for n in order if n in drop]; order = [n for n in order if n not in drop]; gone and print('  taken out: ' + ' '.join(gone))
    R = dict(asset=S[0][0]['asset'], scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=S[0][0]['samplers'], accessors=[], bufferViews=[]); [R.__setitem__(k, v) for k, v in S[0][0].items() if k not in R and k != 'buffers']; B = bytearray(); done = {}

    def once(kind, k, i, f):
        q = (kind, k, i)
        if q not in done: v = f(dict(S[k][0][kind][i])); R[kind].append(v); done[q] = len(R[kind]) - 1
        return done[q]

    def view(k, i):
        def f(v):
            while len(B) % 4: B.append(0)
            o = v.get('byteOffset', 0); d = S[k][1][o:o + v['byteLength']]; v['byteOffset'] = len(B); B.extend(d); return v
        return once('bufferViews', k, i, f)

    def image(k, i): return once('images', k, i, lambda v: {**v, 'bufferView': view(k, v['bufferView'])})

    def tex(k, i): return once('textures', k, i, lambda v: {**v, 'extensions': {'EXT_texture_webp': {'source': image(k, v['extensions']['EXT_texture_webp']['source'])}}})

    def mat(k, i):
        def f(v): p = dict(v['pbrMetallicRoughness']); t = p.get('baseColorTexture'); p.update(baseColorTexture={**t, 'index': tex(k, t['index'])}) if t else None; return {**v, 'pbrMetallicRoughness': p}
        return once('materials', k, i, f)

    def acc(k, i): return once('accessors', k, i, lambda v: {**v, 'bufferView': view(k, v['bufferView'])})

    def mesh(k, i): return once('meshes', k, i, lambda v: {**v, 'primitives': [{**p, 'attributes': {n: acc(k, a) for n, a in p['attributes'].items()}, 'indices': acc(k, p['indices']), 'material': mat(k, p['material'])} for p in v['primitives']]})

    def node(k, i):
        v = dict(S[k][0]['nodes'][i])
        if 'mesh' in v: v['mesh'] = mesh(k, v['mesh'])
        if 'children' in v: v['children'] = [node(k, c) for c in v['children']]
        R['nodes'].append(v); return len(R['nodes']) - 1
    for n in order: R['scenes'][0]['nodes'].append(node(*pick[n]))
    while len(B) % 4: B.append(0)
    R['buffers'] = [dict(byteLength=len(B))]; js = json.dumps({k: v for k, v in R.items() if v != []}, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
    with open(out + '.tmp', 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(B)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(B), b'BIN\0') + bytes(B))
    a = os.path.getsize(old); os.replace(out + '.tmp', out); print(f'{out}: {len(order)} models, {len(R["images"])} pictures, {a / 1e6:.2f} → {os.path.getsize(out) / 1e6:.2f} MB')


def names(p): J = read(p)[0]; return [J['nodes'][i]['name'] for i in J['scenes'][0]['nodes']]


if __name__ == '__main__':
    o = [a[4:] for a in sys.argv[1:] if a.startswith('out=')]; f = [a for a in sys.argv[1:] if '=' not in a]; drop = {n for a in sys.argv[1:] if a.startswith('drop=') for n in a[5:].split(',')}; only = {n for a in sys.argv[1:] if a.startswith('only=') for n in a[5:].split(',')}
    if 'names=1' in sys.argv: print(','.join(names(f[0])))
    else: still = {n for a in sys.argv[1:] if a.startswith('still=') for n in a[6:].split(',')}; graft(f[0], f[1:], o[0] if o else f[0], drop | ({n for p in f for n in names(p)} - only if only else set()), still)
