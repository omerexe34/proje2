"""Minimal glTF writer for the headgear kit: numpy meshes + PIL images -> GLB with WebP textures.

Own writer instead of Blender's exporter because we need several materials with the same name (every helmet has its own PAINT_Helmet with its
own mask), lossless masks and normal maps, and exact control over normals. Materials are plain dicts:
  dict(name='PAINT_Helmet', color=(r, g, b) linear, rough=, metal=, map=Tex, normal=Tex, orm=Tex, nscale=1, coat=, coat_rough=, double=False)
"""
import io, json, struct
import numpy as np
from PIL import Image


class Tex:
    """An image to embed. Equal objects are embedded once."""
    def __init__(self, img, lossless=True, quality=88, repeat=False, name=''):
        self.img = img if isinstance(img, Image.Image) else Image.fromarray(np.clip(np.asarray(img) * (255 if np.asarray(img).dtype.kind == 'f' else 1) + (0.5 if np.asarray(img).dtype.kind == 'f' else 0), 0, 255).astype(np.uint8))
        self.lossless, self.quality, self.repeat, self.name = lossless, quality, repeat, name
        self._b = None

    def bytes(self):
        if self._b is None:
            f = io.BytesIO(); im = self.img if self.img.mode == 'RGBA' else self.img.convert('RGB')
            im.save(f, 'WEBP', lossless=self.lossless, quality=100 if self.lossless else self.quality, method=6, exact=True)
            self._b = f.getvalue()
        return self._b


def dedupe(P, N, U, C, F):
    key = np.concatenate([np.round(P * 1e6), np.round(N * 1e3), np.round(U * 1e5), np.round(C * 1e3)], 1).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    order = np.argsort(first); rank = np.empty_like(order); rank[order] = np.arange(len(order))
    f = first[order]
    return P[f], N[f], U[f], C[f], rank[inv][F]


def write_glb(path, items, mats, scale=0.001, extra=None):
    """items: {node name: Mesh}; mats: {key used in Mesh.M: material dict}. Returns a report per item.
    extra: {node: {attribute name (with leading underscore): function(positions in mm) -> values 0..1}}."""
    G = dict(asset=dict(version='2.0', generator='Dik Inis gear_head.py'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[],
             textures=[], images=[], samplers=[], accessors=[], bufferViews=[], buffers=[], extensionsUsed=[], extensionsRequired=[])
    blob = bytearray(); matidx, teximg, texidx = {}, {}, {}

    def view(data, target=None):
        while len(blob) % 4: blob.append(0)
        v = dict(buffer=0, byteOffset=len(blob), byteLength=len(data))
        if target: v['target'] = target
        blob.extend(data); G['bufferViews'].append(v)
        return len(G['bufferViews']) - 1

    def accessor(a, ctype, typ, target, norm=False, minmax=False):
        d = dict(bufferView=view(a.tobytes(), target), componentType=ctype, count=len(a), type=typ)
        if norm: d['normalized'] = True
        if minmax: d['min'], d['max'] = [float(x) for x in a.min(0)], [float(x) for x in a.max(0)]
        G['accessors'].append(d)
        return len(G['accessors']) - 1

    def ext(name, req=False):
        if name not in G['extensionsUsed']: G['extensionsUsed'].append(name)
        if req and name not in G['extensionsRequired']: G['extensionsRequired'].append(name)

    def texture(t):
        if id(t) in texidx: return dict(index=texidx[id(t)])
        b = t.bytes()
        if b not in teximg:
            G['images'].append(dict(bufferView=view(b), mimeType='image/webp', **({'name': t.name} if t.name else {}))); teximg[b] = len(G['images']) - 1
        s = dict(magFilter=9729, minFilter=9987, wrapS=10497 if t.repeat else 33071, wrapT=10497 if t.repeat else 33071)
        if s not in G['samplers']: G['samplers'].append(s)
        ext('EXT_texture_webp', True)
        G['textures'].append(dict(sampler=G['samplers'].index(s), extensions=dict(EXT_texture_webp=dict(source=teximg[b])))); texidx[id(t)] = len(G['textures']) - 1
        return dict(index=texidx[id(t)])

    def material(key):
        if key in matidx: return matidx[key]
        m = mats[key]; c = m.get('color', (1, 1, 1))
        pbr = dict(baseColorFactor=[float(c[0]), float(c[1]), float(c[2]), 1.0], roughnessFactor=float(m.get('rough', 0.5)), metallicFactor=float(m.get('metal', 0)))
        d = dict(name=m.get('name', key), pbrMetallicRoughness=pbr)
        if m.get('map'): pbr['baseColorTexture'] = texture(m['map'])
        if m.get('orm'):
            pbr['metallicRoughnessTexture'] = texture(m['orm']); pbr['roughnessFactor'] = float(m.get('rough', 1.0)); pbr['metallicFactor'] = float(m.get('metal', 1.0))
            if m.get('ao', True): d['occlusionTexture'] = dict(**texture(m['orm']), strength=float(m.get('ao_strength', 1)))
        if m.get('normal'): d['normalTexture'] = dict(**texture(m['normal']), scale=float(m.get('nscale', 1)))
        if m.get('coat'):
            ext('KHR_materials_clearcoat'); cc = dict(clearcoatFactor=float(m['coat']), clearcoatRoughnessFactor=float(m.get('coat_rough', 0.05)))
            if m.get('coat_map'): cc['clearcoatTexture'] = texture(m['coat_map'])
            d.setdefault('extensions', {})['KHR_materials_clearcoat'] = cc
        if m.get('sheen'):
            ext('KHR_materials_sheen'); d.setdefault('extensions', {})['KHR_materials_sheen'] = dict(sheenColorFactor=[float(x) for x in m['sheen']], sheenRoughnessFactor=float(m.get('sheen_rough', 0.5)))
        if m.get('alpha'): d['alphaMode'] = m['alpha']; d['alphaCutoff'] = m.get('cutoff', 0.5)
        if m.get('double'): d['doubleSided'] = True
        G['materials'].append(d); matidx[key] = len(G['materials']) - 1
        return matidx[key]

    report = {}
    for name, me in items.items():
        me.clean(); prims = []; nv = 0; order = list(dict.fromkeys(me.M)); M = np.array([order.index(x) for x in me.M])
        order_idx = sorted(range(len(order)), key=lambda i: (not order[i].startswith('PAINT'), order[i]))
        for i in order_idx:
            F = me.F[M == i]; used, inv = np.unique(F, return_inverse=True); F = inv.reshape(-1, 3)
            P, N, U, C, F = dedupe(me.P[used] * scale, me.N[used], me.UV[used], me.C[used], F)
            l = np.linalg.norm(N, axis=1, keepdims=True); N = np.where(np.abs(l - 1) < 1e-6, N, N / l)          # what comes from a finished file stays bit for bit: its lighter version in simple.bin is found by that
            col = np.c_[np.clip(C * 255 + 0.5, 0, 255), np.full(len(C), 255)].astype(np.uint8)
            at = dict(POSITION=accessor(P.astype('<f4'), 5126, 'VEC3', 34962, minmax=True), NORMAL=accessor(N.astype('<f4'), 5126, 'VEC3', 34962),
                      TEXCOORD_0=accessor(U.astype('<f4'), 5126, 'VEC2', 34962), COLOR_0=accessor(col, 5121, 'VEC4', 34962, norm=True))
            for k, f in ((extra or {}).get(name) or {}).items(): at[k] = accessor(np.asarray(f(P / scale), '<f4').reshape(-1, 1), 5126, 'SCALAR', 34962)
            idx = F.ravel(); idx = accessor(idx.astype('<u2') if len(P) < 65535 else idx.astype('<u4'), 5123 if len(P) < 65535 else 5125, 'SCALAR', 34963)
            prims.append(dict(attributes=at, indices=idx, material=material(order[i]), mode=4)); nv += len(P)
        G['meshes'].append(dict(name=name, primitives=prims)); G['nodes'].append(dict(name=name, mesh=len(G['meshes']) - 1)); G['scenes'][0]['nodes'].append(len(G['nodes']) - 1)
        lo, hi = me.P.min(0), me.P.max(0)
        report[name] = dict(tris=int(len(me.F)), verts=int(nv), draws=len(prims), size=[round(float(x)) for x in hi - lo], min=[round(float(x)) for x in lo], max=[round(float(x)) for x in hi],
                            mats={mats[order[i]].get('name', order[i]): int((M == i).sum()) for i in order_idx})
    for k in ('extensionsUsed', 'extensionsRequired', 'textures', 'images', 'samplers'):
        if not G[k]: del G[k]
    while len(blob) % 4: blob.append(0)
    G['buffers'] = [dict(byteLength=len(blob))]
    js = json.dumps(G, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(blob))); f.write(struct.pack('<I4s', len(js), b'JSON')); f.write(js)
        f.write(struct.pack('<I4s', len(blob), b'BIN\0')); f.write(blob)
    return report
