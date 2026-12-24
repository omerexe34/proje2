"""Small GLB writer for baked, unlit models: 16-bit positions and texture coordinates, WebP pictures inside the file.

Material names tell the game what to do: BK_* one picture, opaque, alpha = paint mask (1 = as baked, 0.5 = fully re-colourable) ·
BA_* cut-out by alpha · BE_* like BK_ with a glow at night."""
import io, json, struct
import numpy as np


def webp(rgba, quality=88, lossless=False, alpha=80):
    from PIL import Image
    a = np.clip(np.asarray(rgba) * 255 + 0.5, 0, 255).astype(np.uint8); a = a[..., :3] if a.shape[-1] == 4 and (a[..., 3] == 255).all() else a; f = io.BytesIO(); Image.fromarray(a).save(f, 'WEBP', quality=quality, method=5, lossless=lossless, alpha_quality=alpha, exact=True); return f.getvalue()


def to_game(V): return np.stack([V[..., 0], V[..., 2], -V[..., 1]], -1)


class Glb:
    def __init__(s): s.j = dict(asset=dict(version='2.0', generator='dik-inis bake'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], accessors=[], bufferViews=[], buffers=[], extensionsUsed=['KHR_mesh_quantization', 'KHR_materials_unlit', 'EXT_texture_webp'], extensionsRequired=['KHR_mesh_quantization']); s.b = bytearray(); s.tex = {}

    def _view(s, data, target=None):
        while len(s.b) % 4: s.b.append(0)
        v = dict(buffer=0, byteOffset=len(s.b), byteLength=len(data)); s.b += data
        if target: v['target'] = target
        s.j['bufferViews'].append(v); return len(s.j['bufferViews']) - 1

    def _acc(s, a, ctype, kind, target, norm=False, stride=0, mm=False):
        if a.ndim == 2 and a.shape[1] == 3 and a.dtype in (np.int16, np.uint16): a = np.column_stack([a, np.zeros(len(a), a.dtype)]); stride = 8
        v = s._view(a.tobytes(), target); q = dict(bufferView=v, componentType=ctype, count=len(a), type=kind)
        if norm: q['normalized'] = True
        if stride: s.j['bufferViews'][v]['byteStride'] = stride
        if mm: b = a[:, :3]; q['min'] = [int(x) for x in b.min(0)]; q['max'] = [int(x) for x in b.max(0)]
        s.j['accessors'].append(q); return len(s.j['accessors']) - 1

    def picture(s, key, rgba, quality=88, alpha=80):
        if key not in s.tex: s.j['images'].append(dict(bufferView=s._view(webp(rgba, quality, alpha=alpha)), mimeType='image/webp', name=key)); i = len(s.j['images']) - 1; s.j['textures'].append(dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=i)))); s.tex[key] = len(s.j['textures']) - 1
        return s.tex[key]

    def material(s, name, tex=None, cut=False, double=False):
        m = dict(name=name, pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=1.0), extensions=dict(KHR_materials_unlit={}))
        if tex is not None: m['pbrMetallicRoughness']['baseColorTexture'] = dict(index=tex)
        if cut: m['alphaMode'] = 'MASK'; m['alphaCutoff'] = 0.5
        if double: m['doubleSided'] = True
        s.j['materials'].append(m); return len(s.j['materials']) - 1

    def mesh(s, name, V, uv, tri, mat, extras=None, colors=None):
        """V in builder axes (n, 3), uv 0..1 with v downwards (n, 2), tri (m, 3)."""
        P = to_game(np.asarray(V, np.float64)); lo, hi = P.min(0), P.max(0); c = (lo + hi) / 2; r = max(float((hi - lo).max()) / 2, 1e-6); q = np.round((P - c) / r * 32767).astype(np.int16); at = dict(POSITION=s._acc(q, 5122, 'VEC3', 34962, True, mm=True), TEXCOORD_0=s._acc(np.round(np.clip(uv, 0, 1) * 65535).astype(np.uint16), 5123, 'VEC2', 34962, True))
        if colors is not None: at['COLOR_0'] = s._acc(np.round(np.clip(colors, 0, 1) * 255).astype(np.uint8), 5121, 'VEC4', 34962, True)
        big = len(P) > 65535; ix = s._acc(np.asarray(tri).astype(np.uint32 if big else np.uint16).reshape(-1), 5125 if big else 5123, 'SCALAR', 34963); s.j['meshes'].append(dict(name=name, primitives=[dict(attributes=at, indices=ix, material=mat)])); n = dict(name=name, mesh=len(s.j['meshes']) - 1, translation=[float(x) for x in c], scale=[r] * 3)
        if extras: n['extras'] = extras
        s.j['nodes'].append(n); s.j['scenes'][0]['nodes'].append(len(s.j['nodes']) - 1)

    def save(s, path):
        import os
        for k in ('textures', 'images', 'materials', 'samplers'):
            if not s.j[k]: del s.j[k]
        while len(s.b) % 4: s.b.append(0)
        s.j['buffers'] = [dict(byteLength=len(s.b))]; js = json.dumps(s.j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path + '.tmp', 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(s.b)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(s.b), b'BIN\0') + bytes(s.b))
        os.replace(path + '.tmp', path); return os.path.getsize(path)


def weld(V, uv, tri, extra=None):
    """Triangle corners (n, 3) → shared vertices. V, uv per corner."""
    k = np.column_stack([np.round(V.reshape(-1, 3) * 4000), np.round(uv.reshape(-1, 2) * 65535)] + ([np.round(extra.reshape(-1, extra.shape[-1]) * 255)] if extra is not None else [])).astype(np.int64); _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); return first, inv.reshape(-1, 3)
