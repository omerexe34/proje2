"""New picture for a model of a kit, nothing else: the house is built and baked again, and if the layout of the picture has come out the same (it does, as long as the generator makes the same shapes), only the
picture in the file is replaced. Shapes, triangles, the lighter versions (simple.bin) and the lists stay as they are.
  python tools/bake/repaint.py galata_c,galata_g [kit=galata] [gen=folder with the generator the model was baked from] [out=tmp/made/paint] [rays=1: share of the usual rays]     → <out>/<model>.webp
  python tools/bake/repaint.py put kit=assets/models/kit_galata.glb [to=other.glb] tmp/made/paint/galata_c.webp …"""
import io, json, os, struct, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); A = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); F = [a for a in sys.argv[1:] if '=' not in a]
import numpy as np
CT = {5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; NC = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)


def load(path): d = open(path, 'rb').read(); n = struct.unpack('<I', d[12:16])[0]; return json.loads(d[20:20 + n]), d[28 + n:]


def parts(j, name): return j['meshes'][[q for q in j['nodes'] if q.get('name') == name][0]['mesh']]['primitives']


def uvs(j, B, name):
    L = []
    for p in parts(j, name): a = j['accessors'][p['attributes']['TEXCOORD_0']]; v = j['bufferViews'][a['bufferView']]; t = np.dtype(CT[a['componentType']]); c = NC[a['type']]; x = np.ndarray((a['count'], c), t, B, v.get('byteOffset', 0) + a.get('byteOffset', 0), (v.get('byteStride') or t.itemsize * c, t.itemsize)); L.append(x / (65535. if t == np.dtype('<u2') else 1.))
    return np.concatenate(L)


def image(j, name): t = {j['textures'][j['materials'][p['material']]['pbrMetallicRoughness']['baseColorTexture']['index']]['extensions']['EXT_texture_webp']['source'] for p in parts(j, name)}; assert len(t) == 1, (name, t); return t.pop()


def put(path, to, pics):
    """Replaces the pictures; every other piece of the file keeps its bytes."""
    j, B = load(path); new = {}
    for f in pics: name = os.path.basename(f)[:-5]; new[j['images'][image(j, name)]['bufferView']] = (name, open(f, 'rb').read())
    out = bytearray(); was = {}
    for i, v in enumerate(j['bufferViews']):
        b = new[i][1] if i in new else B[v.get('byteOffset', 0):v.get('byteOffset', 0) + v['byteLength']]; was[i] = v['byteLength']; out += b'\0' * (-len(out) % 4); v['byteOffset'] = len(out); v['byteLength'] = len(b); out += b
    out += b'\0' * (-len(out) % 4); j['buffers'][0]['byteLength'] = len(out); s = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode(); s += b' ' * (-len(s) % 4)
    o = struct.pack('<III', 0x46546C67, 2, 28 + len(s) + len(out)) + struct.pack('<II', len(s), 0x4E4F534A) + s + struct.pack('<II', len(out), 0x004E4942) + bytes(out); open(to, 'wb').write(o)
    for i, (name, b) in new.items(): print(f'{name}: picture {was[i]} -> {len(b)} bytes')
    print(f'{to}: {len(o)} bytes')


if F[0] == 'put': put(A['kit'], A.get('to', A['kit']), F[1:]); sys.exit()
gen = os.path.abspath(A.get('gen', HERE)); sys.path.insert(0, gen)
import importlib
import bake as BK, surf as S, glb
from look import Look
from scipy.spatial import cKDTree
kit = A.get('kit', 'galata'); K = importlib.import_module('kit_' + kit); import kit_galata as NIGHT; S.CALM = True; K.KB.render, K.KB.siding = S.night_walls(K.KB); out = A.get('out', 'tmp/made/paint'); os.makedirs(out, exist_ok=True); j, B = load(os.path.join(HERE, '..', '..', 'assets', 'models', f'kit_{kit}.glb')); share = float(A.get('rays', 1)); real = BK.bake
BK.GHOST.setdefault('galata_g', lambda c: (c[:, 0] > 2.05) & (c[:, 0] < 6.95) & (c[:, 1] < -0.24) & (c[:, 1] > -0.60) & (c[:, 2] > 4.86) & (c[:, 2] < 6.30))


def quick(m, look, W, H=None, **kw):
    look.wide = getattr(NIGHT, 'WIDE', (0.55, 12)); look.wide = (look.wide[0], max(1, round(look.wide[1] * share))); kw.update({k: max(1, round(kw[k] * share)) for k in ('n_sun', 'n_sky', 'gloss') if k in kw}); return real(m, look, W, H, **kw)


BK.bake = K.bake = quick
for name in F[0].split(','):
    t = time.time(); d = K.bake_house(name); H, W = d.rgba.shape[:2]; px = lambda a: np.stack([a[:, 0] * W, a[:, 1] * H], 1); e = cKDTree(px(np.asarray(d.uvt).reshape(-1, 2))).query(px(uvs(j, B, name)))[0]; same = 100 * (e < 0.1).mean(); f = os.path.join(out, name + '.webp')
    if same < 99.5: print(f'{name}: only {same:.1f} % of the points lie where they are in the file: the generator makes other shapes now, no picture written', flush=True); continue
    was = j['bufferViews'][j['images'][image(j, name)]['bufferView']]['byteLength']; ql, b = next((ql, b) for ql in range(90, 40, -2) if len(b := glb.webp(d.rgba, ql)) <= was or ql == 42)          # never larger than the picture it replaces
    open(f, 'wb').write(b); print(f'{name}: layout the same ({same:.2f} %), picture {W}x{H}, quality {ql}, {was} -> {len(b)} bytes, {time.time() - t:.0f} s', flush=True)
