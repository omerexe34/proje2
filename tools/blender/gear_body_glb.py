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
        d = dict(bufferView=view(k[0], target, stride), componentType=ct, count=len(a), type=typ); d.update(dict(normalized=True) if norm else {}); d.update(dict(min=[float(x) for x in a.min(0)], max=[float(x) for x in a.max(0)]) if mm else {}); G['accessors'].append(d); seen[k] = len(G['accessors']) - 1; return seen[k]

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
                (J, W), P, F = g.get('own', {}).get(r, (g['J'], g['W'])), g['P'][r].astype('<f4'), g['F'].ravel().astype('<u2'); at = dict(POSITION=acc(P, 5126, 'VEC3', mm=True), NORMAL=acc(np.c_[np.round(g['N'][r] * 32767), np.zeros(len(P))].astype('<i2'), 5122, 'VEC3', norm=True, stride=8), TEXCOORD_0=acc(g['U'].astype('<f4'), 5126, 'VEC2'), COLOR_0=acc(np.c_[np.clip(g['C'] * 255, 0, 255), np.clip(g['C'] * 255, 0, 255), np.clip(g['C'] * 255, 0, 255), np.full(len(P), 255)].astype('u1'), 5121, 'VEC4', norm=True), JOINTS_0=acc(J.astype('u1'), 5121, 'VEC4'), WEIGHTS_0=acc(W.astype('u1'), 5121, 'VEC4', norm=True))
                pr.append(dict(attributes=at, indices=acc(F, 5123, 'SCALAR', 34963), material=material(g['mat'])))
            G['meshes'].append(dict(name=f'{n}__{r}', primitives=pr)); G['nodes'].append(dict(name=f'{n}__{r}', mesh=len(G['meshes']) - 1)); G['scenes'][0]['nodes'].append(len(G['nodes']) - 1)
    while len(blob) % 4: blob.append(0)
    G['buffers'] = [dict(byteLength=len(blob))]; js = json.dumps(G, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(blob)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
