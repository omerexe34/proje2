"""Writer of the body gear kit: every item once per rider (node <item>__<rider>), all copies share triangles, uv, colours and skin weights."""
import json, struct
import numpy as np
from gear_body_base import BONES, RIDERS


def write_glb(path, items, mats, riders=RIDERS):
    """items: {name: [group]}, group = dict(mat, F, U, C, J, W, P = {rider: metres}, N = {rider}). mats: {key: material dict, see gear_head_glb}."""
    G = dict(asset=dict(version='2.0', generator='Dik Inis gear_body.py'), scene=0, scenes=[dict(nodes=[], extras=dict(bones=BONES))], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[], accessors=[], bufferViews=[], buffers=[], extensionsUsed=['EXT_texture_webp', 'KHR_mesh_quantization'], extensionsRequired=['EXT_texture_webp', 'KHR_mesh_quantization']); blob = bytearray(); tex, mi, seen = {}, {}, {}

    def view(d, target=None, stride=0):
        while len(blob) % 4: blob.append(0)
        v = dict(buffer=0, byteOffset=len(blob), byteLength=len(d)); v.update(dict(target=target) if target else {}); v.update(dict(byteStride=stride) if stride else {}); blob.extend(d); G['bufferViews'].append(v); return len(G['bufferViews']) - 1

    def acc(a, ct, typ, target=34962, norm=False, mm=False, stride=0):
        k = (a.tobytes(), typ, ct)
        if k in seen: return seen[k]
        d = dict(bufferView=view(k[0], target, stride), componentType=ct, count=len(a), type=typ); d.update(dict(normalized=True) if norm else {}); d.update(dict(min=[float(x) for x in a.min(0)[:3]], max=[float(x) for x in a.max(0)[:3]]) if mm else {}); G['accessors'].append(d); seen[k] = len(G['accessors']) - 1; return seen[k]

    def texture(t):
        if id(t) not in tex:
            G['images'].append(dict(bufferView=view(t.bytes()), mimeType='image/webp', name=t.name)); s = dict(magFilter=9729, minFilter=9987, wrapS=10497 if t.repeat else 33071, wrapT=10497 if t.repeat else 33071)
            if s not in G['samplers']: G['samplers'].append(s)
            G['textures'].append(dict(sampler=G['samplers'].index(s), extensions=dict(EXT_texture_webp=dict(source=len(G['images']) - 1)))); tex[id(t)] = len(G['textures']) - 1
        return dict(index=tex[id(t)])

    def material(k):
        if k not in mi:
            m = mats[k]; G['materials'].append(dict(name=m['name'], pbrMetallicRoughness=dict(baseColorTexture=texture(m['map']), metallicRoughnessTexture=texture(m['orm']), roughnessFactor=1.0, metallicFactor=1.0), normalTexture=dict(**texture(m['normal']), scale=1.0), occlusionTexture=texture(m['orm']))); mi[k] = len(G['materials']) - 1
        return mi[k]
    for n, gs in items.items():
        for r in riders:
            pr = []
            for g in gs:
                (J, W), P, F = g.get('own', {}).get(r, (g['J'], g['W'])), g['P'][r].astype(float), g['F'].ravel().astype('<u2'); c = (P.min(0) + P.max(0)) / 2; s = float(np.ptp(P, axis=0).max() / 2); box = [round(float(x), 6) for x in (*c, s)]; Q = np.round((P - box[:3]) / box[3] * 32766).clip(-32767, 32767); flat = g['U'].min() > -.02 and g['U'].max() < 1.02          # places: 16 bits within a box (extras, unpacked in bodygear.js): half the size
                at = dict(POSITION=acc(np.c_[Q, np.zeros(len(P))].astype('<i2'), 5122, 'VEC3', norm=True, mm=True, stride=8), NORMAL=acc(np.c_[np.round(g['N'][r] * 127), np.zeros(len(P))].astype('i1'), 5120, 'VEC3', norm=True, stride=4), TEXCOORD_0=acc(np.round(g['U'].clip(0, 1) * 65535).astype('<u2'), 5123, 'VEC2', norm=True) if flat else acc(g['U'].astype('<f4'), 5126, 'VEC2'), COLOR_0=acc(np.c_[np.clip(g['C'] * 255, 0, 255), np.clip(g['C'] * 255, 0, 255), np.clip(g['C'] * 255, 0, 255), np.where(g['A'], 255, 0) if 'A' in g else np.full(len(P), 255)].astype('u1'), 5121, 'VEC4', norm=True), JOINTS_0=acc(J.astype('u1'), 5121, 'VEC4'), WEIGHTS_0=acc(W.astype('u1'), 5121, 'VEC4', norm=True))
                pr.append(dict(attributes=at, indices=acc(F, 5123, 'SCALAR', 34963), material=material(g['mat']), extras=dict(box=box)))
            G['meshes'].append(dict(name=f'{n}__{r}', primitives=pr)); G['nodes'].append(dict(name=f'{n}__{r}', mesh=len(G['meshes']) - 1)); G['scenes'][0]['nodes'].append(len(G['nodes']) - 1)
    while len(blob) % 4: blob.append(0)
    G['buffers'] = [dict(byteLength=len(blob))]; js = json.dumps(G, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(blob)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(blob), b'BIN\0') + blob)


def read_glb(path):
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; return json.loads(b[20:20 + n]), b[28 + n:]


def graft_glb(old, new, out, drop=(), take=None):
    """Puts the nodes of `new` into `old` (same names are replaced, everything else stays byte for byte) and leaves out what nobody uses any more. drop: names (without the rider) to remove; take: only these from `new`."""
    files = [read_glb(old), read_glb(new)]; base = lambda n: n['name'].rsplit('__', 1)[0]; files[1][0]['nodes'] = [n for n in files[1][0]['nodes'] if take is None or base(n) in take]; have = {n['name'] for n in files[1][0]['nodes']}; G = {k: files[0][0][k] for k in ('asset', 'scene', 'extensionsUsed', 'extensionsRequired')}; G.update(scenes=[dict(files[1][0]['scenes'][0], nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[], accessors=[], bufferViews=[]); blob, memo = bytearray(), {}
    if files[0][0]['scenes'][0]['extras'] != files[1][0]['scenes'][0]['extras']: raise SystemExit('the two files have different bones')

    def put(kind, o):
        k = (kind, json.dumps(o, sort_keys=True))
        if k not in memo: G[kind].append(o); memo[k] = len(G[kind]) - 1
        return memo[k]
    for f, (S, B) in enumerate(files):
        def view(i):
            v = dict(S['bufferViews'][i]); a = v.get('byteOffset', 0); d = B[a:a + v['byteLength']]; k = (d, v.get('target'), v.get('byteStride'))
            if k not in memo:
                while len(blob) % 4: blob.append(0)
                v.update(buffer=0, byteOffset=len(blob)); blob.extend(d); G['bufferViews'].append(v); memo[k] = len(G['bufferViews']) - 1
            return memo[k]
        acc = lambda i: put('accessors', dict(S['accessors'][i], bufferView=view(S['accessors'][i]['bufferView'])))

        def tex(t):
            q = S['textures'][t['index']]; im = S['images'][q['extensions']['EXT_texture_webp']['source']]; return dict(t, index=put('textures', dict(sampler=put('samplers', S['samplers'][q['sampler']]), extensions=dict(EXT_texture_webp=dict(source=put('images', dict(im, bufferView=view(im['bufferView']))))))))

        def mat(i): m = json.loads(json.dumps(S['materials'][i])); p = m['pbrMetallicRoughness']; p['baseColorTexture'], p['metallicRoughnessTexture'] = tex(p['baseColorTexture']), tex(p['metallicRoughnessTexture']); m['normalTexture'], m['occlusionTexture'] = tex(m['normalTexture']), tex(m['occlusionTexture']); return put('materials', m)
        for n in S['nodes']:
            if f == 0 and (n['name'] in have or n['name'].rsplit('__', 1)[0] in drop): continue
            m = S['meshes'][n['mesh']]; G['meshes'].append(dict(name=m['name'], primitives=[dict(p, attributes={k: acc(a) for k, a in p['attributes'].items()}, indices=acc(p['indices']), material=mat(p['material'])) for p in m['primitives']])); G['nodes'].append(dict(name=n['name'], mesh=len(G['meshes']) - 1)); G['scenes'][0]['nodes'].append(len(G['nodes']) - 1)
    while len(blob) % 4: blob.append(0)
    G['buffers'] = [dict(byteLength=len(blob))]; js = json.dumps(G, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
    with open(out, 'wb') as h: h.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(blob)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    return G
