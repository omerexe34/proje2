"""Rider generator A, part 4: writes the GLB directly (skeleton, skins, morph targets, WebP textures).

Doing it here instead of through Blender's exporter keeps the high-poly vertex normals, lets every texture have its own
WebP mode (lossless for the paint masks, lossy for normals) and makes the output reproducible byte for byte.
All geometry comes in Blender axes and is converted to game axes: (x, y, z) -> (x, z, -y).
"""
import io, json, struct
import numpy as np

G = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)            # Blender -> game


def quat(R):
    """Rotation matrix -> (x, y, z, w)."""
    m = R; t = np.trace(m)
    if t > 0: s = np.sqrt(t + 1) * 2; q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    else:
        i = int(np.argmax(np.diag(m))); j, k = (i + 1) % 3, (i + 2) % 3; s = np.sqrt(1 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0, 0, 0, (m[k, j] - m[j, k]) / s]; q[i] = s / 4; q[j] = (m[j, i] + m[i, j]) / s; q[k] = (m[k, i] + m[i, k]) / s
    q = np.array(q); return q / np.linalg.norm(q)


class GLB:
    def __init__(self):
        self.j = dict(asset=dict(version='2.0', generator='Dik Inis rider_a'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], accessors=[], bufferViews=[], materials=[])
        self.bin = bytearray(); self.used = set(); self._img = {}

    def view(self, data, target=None):
        while len(self.bin) % 4: self.bin.append(0)
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data)); self.bin += data
        if target: v['target'] = target
        self.j['bufferViews'].append(v); return len(self.j['bufferViews']) - 1

    def acc(self, a, kind, target=34962, norm=False, minmax=False):
        a = np.ascontiguousarray(a); ct = {'f': 5126, 'B': 5121, 'H': 5123, 'I': 5125, 'b': 5120, 'h': 5122}[a.dtype.char if a.dtype.char != 'L' else 'I']
        d = dict(bufferView=self.view(a.tobytes(), target), componentType=ct, count=len(a), type=kind)
        if norm: d['normalized'] = True
        if minmax: d['min'] = [float(v) for v in a.min(0)]; d['max'] = [float(v) for v in a.max(0)]
        self.j['accessors'].append(d); return len(self.j['accessors']) - 1

    def node(self, **kw): self.j['nodes'].append(kw); return len(self.j['nodes']) - 1

    def image(self, im, lossless=False, quality=88, name='tex'):
        key = id(im)
        if key in self._img: return self._img[key][0]
        b = io.BytesIO(); im.save(b, 'WEBP', lossless=lossless, quality=100 if lossless else quality, method=6, exact=False); self.used.add('EXT_texture_webp')
        self.j.setdefault('images', []).append(dict(name=name, mimeType='image/webp', bufferView=self.view(b.getvalue())))
        self.j.setdefault('samplers', [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)])
        self.j.setdefault('textures', []).append(dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=len(self.j['images']) - 1))))
        t = len(self.j['textures']) - 1; self._img[key] = (t, im, len(b.getvalue())); return t

    def material(self, name, color=(1, 1, 1), rough=0.8, metal=0.0, mask=None, normal=None, orm=None, normal_scale=1.0, double=False, extra=None):
        """mask / normal / orm: (PIL image, encode options) or None. orm = occlusion R, roughness G, metalness B (then rough/metal multiply)."""
        p = dict(baseColorFactor=[*map(float, color), 1.0], roughnessFactor=float(rough), metallicFactor=float(metal)); m = dict(name=name, pbrMetallicRoughness=p)
        if mask: p['baseColorTexture'] = dict(index=self.image(mask[0], name=name + '_mask', **mask[1]))
        if normal: m['normalTexture'] = dict(index=self.image(normal[0], name=name + '_normal', **normal[1]), scale=normal_scale)
        if orm: t = self.image(orm[0], name=name + '_orm', **orm[1]); m['occlusionTexture'] = dict(index=t); p['metallicRoughnessTexture'] = dict(index=t)
        if double: m['doubleSided'] = True
        if extra: m['extensions'] = extra; self.used |= set(extra)
        self.j['materials'].append(m); return len(self.j['materials']) - 1

    def skeleton(self, name, bones, parent, J, frames=None):
        """Bones are written with identity rotation (axes = game axes). Returns the node index of each bone."""
        self.root = self.node(name=name, children=[]); self.j['scenes'][0]['nodes'].append(self.root); self.bone = {}; self.P = {b: G @ np.asarray(J[b], float) for b in bones}
        for b in bones:
            q = self.P[b] - (self.P[parent[b]] if b in parent else 0); self.bone[b] = self.node(name=b, translation=[round(float(v), 6) for v in q])
        for b in bones: self.j['nodes'][self.bone[parent[b]] if b in parent else self.root].setdefault('children', []).append(self.bone[b])
        inv = np.tile(np.eye(4), (len(bones), 1, 1))
        for i, b in enumerate(bones): inv[i, :3, 3] = -np.round(self.P[b], 6)
        # accumulate rounded translations so that bind and node transforms agree exactly
        ib = self.acc(inv.transpose(0, 2, 1).reshape(-1, 16).astype('f'), 'MAT4', None)
        self.j['skins'] = [dict(name=name, joints=[self.bone[b] for b in bones], skeleton=self.bone['hips'], inverseBindMatrices=ib)]; self.bones = list(bones)

    def empty(self, name, bone, loc, x, y):
        """Empty whose local axes are x (forward) and y (up), given in Blender axes."""
        X, Y = G @ np.asarray(x, float), G @ np.asarray(y, float); R = np.stack([X, Y, np.cross(X, Y)], 1)
        n = self.node(name=name, translation=[float(v) for v in G @ np.asarray(loc, float) - self.P[bone]], rotation=[float(v) for v in quat(R)])
        self.j['nodes'][self.bone[bone]].setdefault('children', []).append(n)

    def mesh(self, name, prims, skinned=True, targets=()):
        """prims: list of dicts with V, N, T, mat and optional UV, COL (n,4 0..1), J (n,4 bone index), W (n,4), M ({target: (dV, dN)})."""
        out = []
        for p in prims:
            n = len(p['V']); a = dict(POSITION=self.acc((np.asarray(p['V']) @ G.T).astype('f'), 'VEC3', minmax=True), NORMAL=self.acc((np.asarray(p['N']) @ G.T).astype('f'), 'VEC3'))
            if p.get('UV') is not None: uv = np.asarray(p['UV'], float).copy(); uv[:, 1] = 1 - uv[:, 1]; a['TEXCOORD_0'] = self.acc(uv.astype('f'), 'VEC2')
            if p.get('COL') is not None: a['COLOR_0'] = self.acc(np.round(np.clip(p['COL'], 0, 1) * 255).astype('B'), 'VEC4', norm=True)
            if skinned:
                a['JOINTS_0'] = self.acc(np.asarray(p['J']).astype('B'), 'VEC4'); w = np.asarray(p['W'], float); w = w / w.sum(1, keepdims=True); a['WEIGHTS_0'] = self.acc(w.astype('f'), 'VEC4')
            T = np.asarray(p['T']); idx = T.reshape(-1); q = dict(attributes=a, indices=self.acc(idx.astype('H' if n < 65535 else 'I'), 'SCALAR', 34963), material=p['mat'])
            if targets: q['targets'] = [dict(POSITION=self.acc((np.asarray(p['M'][t][0]) @ G.T).astype('f'), 'VEC3', minmax=True), NORMAL=self.acc((np.asarray(p['M'][t][1]) @ G.T).astype('f'), 'VEC3')) for t in targets]
            out.append(q)
        m = dict(name=name, primitives=out)
        if targets: m['weights'] = [0.0] * len(targets); m['extras'] = dict(targetNames=list(targets))
        self.j['meshes'].append(m); kw = dict(name=name, mesh=len(self.j['meshes']) - 1)
        if skinned: kw['skin'] = 0
        n = self.node(**kw)
        if skinned: self.j['nodes'][self.root].setdefault('children', []).append(n)
        else: self.j['scenes'][0]['nodes'].append(n)
        return n

    def save(self, path):
        if self.used: self.j['extensionsUsed'] = sorted(self.used); self.j['extensionsRequired'] = [e for e in sorted(self.used) if e == 'EXT_texture_webp']
        while len(self.bin) % 4: self.bin.append(0)
        self.j['buffers'] = [dict(byteLength=len(self.bin))]; js = json.dumps(self.j, separators=(',', ':'), ensure_ascii=False).encode(); js += b' ' * (-len(js) % 4)
        if not self.j['materials']: self.j.pop('materials')
        with open(path, 'wb') as f: f.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(js) + 8 + len(self.bin)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(self.bin), b'BIN\0') + self.bin)
        tri = sum(self.j['accessors'][p['indices']]['count'] // 3 for m in self.j['meshes'] for p in m['primitives'])
        return dict(bytes=12 + 16 + len(js) + len(self.bin), triangles=tri, draws=sum(len(m['primitives']) for m in self.j['meshes']), images={self.j['images'][k]['name']: v[2] for k, v in enumerate(self._img.values())} if self._img else {})


def load(path):
    """A finished file as a GLB object that can be added to."""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; g = GLB(); g.j = json.loads(b[20:20 + n]); g.bin = bytearray(b[28 + n:]); g.used = set(g.j.get('extensionsUsed', [])); g.root = g.j['scenes'][0]['nodes'][0]; return g


def arrays(g, name, prim=0):
    """Geometry of a mesh of a loaded file in our axes: V, N, T, UV, COL, J, W (what `mesh` takes)."""
    j = g.j; p = next(m for m in j['meshes'] if m['name'] == name)['primitives'][prim]; ty = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; nc = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
    def get(i): a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = ty[a['componentType']]; k = nc[a['type']]; assert not v.get('byteStride'); x = np.frombuffer(bytes(g.bin[v.get('byteOffset', 0) + a.get('byteOffset', 0):][:a['count'] * k * np.dtype(t).itemsize]), t).reshape(-1, k); return x.astype(float) / np.iinfo(t).max if a.get('normalized') else x
    a = p['attributes']; o = dict(V=get(a['POSITION']).astype(float) @ G, N=get(a['NORMAL']).astype(float) @ G, T=get(p['indices']).reshape(-1, 3).astype(int), J=get(a['JOINTS_0']).astype(int), W=get(a['WEIGHTS_0']).astype(float))
    if 'TEXCOORD_0' in a: uv = get(a['TEXCOORD_0']).astype(float); o['UV'] = np.column_stack([uv[:, 0], 1 - uv[:, 1]])
    if 'COLOR_0' in a: o['COL'] = get(a['COLOR_0'])
    return o


def without(g, name, bones, share=.5):
    """Takes everything out of a mesh that hangs mainly on these bones (the forearms leave `Body`). → triangles taken out"""
    q = arrays(g, name); ids = [g.j['nodes'][k]['name'] for k in g.j['skins'][0]['joints']]; on = np.isin(q['J'], [ids.index(b) for b in bones]); arm = (q['W'] * on).sum(1) > share; keep = ~arm[q['T']].all(1); n = int((~keep).sum())
    if n: T = q['T'][keep]; u, i = np.unique(T, return_inverse=True); exchange(g, name, [{**{k: v[u] for k, v in q.items() if k != 'T'}, 'T': i.reshape(-1, 3)}], {})
    return n


def bare(g):
    """The arms are a part of their own (`Arms`): what `Body` still has of them goes. → triangles taken out"""
    return without(g, 'Body', [f'{x}{s}' for x in ('upperArm', 'foreArm', 'hand') for s in 'RL']) if any(m['name'] == 'Body' for m in g.j['meshes']) else 0


def insert(g, p, img, targets=()):
    """Like `exchange`, but also for a part that the file does not have yet: then it gets a material and a node of its own."""
    name = p.get('node', p['name'].replace('PAINT_', '')); q = p['prims'][0]
    if any(m['name'] == name for m in g.j['meshes']): return exchange(g, name, [q], img, targets)
    m = g.material(q['mat'], rough=1.0, metal=1.0 if 'orm' in img else 0.0, **{k: v for k, v in img.items()}); g.mesh(name, [dict(q, mat=m)], targets=targets)


def exchange(g, name, prims, img, targets=()):
    """Puts new geometry and textures in the place of the mesh `name` (one primitive) of a loaded file; everything else keeps its bytes. img: {mask / normal / orm: (PIL image, encode options)}."""
    j = g.j; at = next(i for i, m in enumerate(j['meshes']) if m['name'] == name); mat = j['meshes'][at]['primitives'][0]['material']; n = g.mesh(name, [dict(q, mat=mat) for q in prims], targets=targets); j['meshes'][at] = j['meshes'].pop(); j['nodes'].pop(); j['nodes'][g.root]['children'].remove(n); M = j['materials'][mat]
    for k, slots in (('mask', [(M['pbrMetallicRoughness'], 'baseColorTexture')]), ('normal', [(M, 'normalTexture')]), ('orm', [(M, 'occlusionTexture'), (M['pbrMetallicRoughness'], 'metallicRoughnessTexture')])):
        if k in img: t = g.image(img[k][0], name=M['name'] + '_' + k, **img[k][1]); [o[s].update(index=t) for o, s in slots]


def tidy(g):
    """Drops what nothing points to any more and packs the rest again in the same order."""
    j = g.j; tex, acc = [], []
    for m in j['materials']:
        for o in (m, m['pbrMetallicRoughness']): tex += [v for v in o.values() if isinstance(v, dict) and 'index' in v]
    keep = sorted({t['index'] for t in tex}, key=lambda t: j['images'][j['textures'][t]['extensions']['EXT_texture_webp']['source']]['name']); im = [j['textures'][t]['extensions']['EXT_texture_webp']['source'] for t in keep]; [t.update(index=keep.index(t['index'])) for t in tex]; j['images'] = [j['images'][i] for i in im]; j['textures'] = [dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=i))) for i in range(len(im))]
    P = [p for m in j['meshes'] for p in m['primitives']]; refs = [(s, 'inverseBindMatrices') for s in j['skins']] + [(o, k) for p in P for o in (p['attributes'], *p.get('targets', [])) for k in o] + [(p, 'indices') for p in P]; new = {}
    for o, k in refs: o[k] = new.setdefault(o[k], len(new))
    j['accessors'] = [j['accessors'][a] for a in new]; old, V, g.bin, j['bufferViews'] = bytes(g.bin), j['bufferViews'], bytearray(), []
    for o in [*j['accessors'], *j['images']]: v = V[o['bufferView']]; s = v.get('byteOffset', 0); o['bufferView'] = g.view(old[s:s + v['byteLength']], v.get('target'))
    return g


def quick(path, parts):
    """Unskinned preview file. parts: (name, V, T, N or None, '#colour', rough[, metal])."""
    from rider_a_sdf import vnormals
    g = GLB()
    for p in parts:
        n, V, T, N, c, r = p[:6]; c = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]; c = [v ** 2.2 for v in c]
        g.mesh(n, [dict(V=V, N=N if N is not None else vnormals(V, T), T=T, mat=g.material('m_' + n, c, r, p[6] if len(p) > 6 else 0.0))], skinned=False)
    return g.save(path)
