"""Generates assets/models/gear_head.glb: helmets, goggles, goggle straps and the four riders' faces (docs/CONTRACT.md, section 7).

  PY=<python with bpy, numpy, scipy, pillow, scikit-image, numba, embreex, xatlas>
  $PY tools/blender/gear_head.py all                    everything (about 15 minutes), then packs the GLB
  $PY tools/blender/gear_head.py helmet_yaris [...]     rebuilds single items (a helmet includes its strap), then packs
  $PY tools/blender/gear_head.py merge a.glb b.glb:helmet_hafif,helmet_enduro     puts files from GitHub together: the first one, and these items of the others
  $PY tools/blender/gear_head.py pack                   packs what is in the cache and prints the item table
  $PY tools/blender/gear_head.py --only helmet_yaris    writes tmp/gear_head/<item>.glb instead of the kit (--quick: also without AO)

Modules: gear_head_geo (surfaces, trimming, meshing, AO), _parts (vents, plates, pads, bolts, straps), _tex (masks, bolt mark, tileable
sheets), _base (straps, buckles), _sdf (signed distance fields: dense mesh, light mesh, atlas, bake), _shells (the six helmets as
fields), _build (field -> item), _soft (goggles, straps), _face (faces and ears), _glb (writer).
The helmets of today: _forms (all six in numbers, and their paint), _shape (the fields these numbers fill), _field (fast fields with numba: true fillets, outlines,
dense mesh with exact normals), _light.mjs (meshoptimizer: fewer triangles, the normals stay exact), _make (field -> item, strap with sliders). They need no Blender:
  bash tools/make.sh gear helmet_yaris,helmet_pist [kaan head:… each=…]       bakes on GitHub too (80 s for one helmet) and looks at the result
Built items are cached (environment variable GEAR_CACHE, default: the scratch folder); GEAR_OUT writes the kit elsewhere for tests. Deterministic: fixed seeds only.
"""
import json, os, pickle, struct, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gear_head_base import *
from gear_head_glb import Tex, write_glb
import gear_head_tex as tx
import gear_head_soft as soft
import gear_head_shells as shells
import gear_head_forms as forms
import gear_head_goggles as goggles
import gear_head_face as faces

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
CACHE = os.environ.get('GEAR_CACHE', os.path.join('tmp', 'gear_head', 'cache'))
OUT, TMP = os.environ.get('GEAR_OUT', os.path.join(ROOT, 'assets/models/gear_head.glb')), os.path.join(ROOT, 'tmp/gear_head')
FACES = ['face_' + w for w in faces.WHO]
HELMETS = list(shells.ALL)
NAMES = HELMETS + list(soft.GOG) + FACES
STRAP = lambda n: n.replace('helmet_', 'strap_')
EXTRA = {n: {'_NECK': faces.NECKW} for n in FACES}          # custom vertex attributes
ORDER = HELMETS + list(soft.GOG) + [STRAP(n) for n in HELMETS]          # the riders' heads have files of their own (face_<rider>.glb)


def encoded(mats):
    """Compresses the textures of a set of materials now, so that they come out of the cache ready to pack."""
    for m in mats.values(): [v.bytes() for v in m.values() if isinstance(v, Tex)]
    return mats


def shared():
    """Materials used by several items: the trim sheet (all black, metal and soft parts), all goggles and straps, all lenses. Kept in the cache."""
    f = os.path.join(CACHE, 'shared.pkl')
    if not os.path.exists(f) or os.path.getmtime(f) < max(os.path.getmtime(m.__file__) for m in (tx, soft, goggles)):
        s = tx.black_sheet(); q = lambda im, **k: Tex(im, lossless=False, repeat=True, **k)
        pickle.dump(encoded(dict(BLACK=dict(name='M_Black', map=q(s[0], name='black_color', quality=86), normal=q(s[1], name='black_normal', quality=86), orm=q(half(s[2]), name='black_orm', quality=84), rough=1.0, metal=1.0),
                                 GOG=paint_mat('Goggles', soft.paint_goggles(), np.ones((1024, 1024), np.float32)), LENS=dict(name='M_Lens', map=Tex(soft.lens_sheet(), lossless=False, quality=93, name='lens'), rough=0.05, metal=1.0))), open(f, 'wb'))
    return pickle.load(open(f, 'rb'))


def half(a): h, w = a.shape[:2]; return a.reshape(h // 2, 2, w // 2, 2, -1).mean((1, 3))


def paint_mat(slot, P, ao=None):
    mk = P.mask(); o = P.orm(ao); d = dict(name='PAINT_' + slot, map=Tex(mk, name=slot.lower() + '_mask'), orm=Tex(o, lossless=False, quality=90, name=slot.lower() + '_orm'), rough=1.0, metal=1.0, ao=ao is not None)
    if np.abs(P.h).max() > 0: d['normal'] = Tex(P.normal(P.mm), lossless=float(np.mean(P.h == 0)) > 0.6, quality=93, name=slot.lower() + '_normal')
    return d


def build(name, quick):
    """-> [(item, mesh, own materials)]"""
    t = time.time()
    if name in shells.ALL and name[7:] in forms.DESIGN:            # new forms (gear_head_forms.py); the others still come from gear_head_shells.py
        from gear_head_make import Made, band, shade
        h = Made(name[7:], quick); s = band(h.H)
        if h.H.KIND == 2: import gear_head_fit as fit; fit.helmet(h.H, h.mesh); fit.strap(h.H, s)
        s.C = s.C * (.3 + .7 * shade(s, (h.mesh,)))[:, None]
        r = [(name, h.mesh, h.mats()), (STRAP(name), s, {})]
    elif name.startswith('strap_') and name[6:] in forms.DESIGN:   # the strap alone, in the shade of the helmet that is there already
        from gear_head_make import band, shade
        h = 'helmet_' + name[6:]; me = load([h])[0][h]; H = forms.load(name[6:]); s = band(H)
        if H.KIND == 2: import gear_head_fit as fit; fit.strap(H, s)
        s.C = s.C * (.3 + .7 * shade(s, (me,)))[:, None]; r = [(name, s, {})]
    elif name in shells.ALL:
        from gear_head_build import Helmet
        h = Helmet(shells.ALL[name](), quick); s = soft.strap(h, name, soft.STRAP_W.get(name, 45.0))
        if not quick: a = vertex_ao(s, (h.mesh,), 48, 30.0); s.C = s.C * (0.35 + 0.65 * a)[:, None]
        r = [(name, h.mesh, h.mats()), (STRAP(name), s, {})]
    elif name in goggles.OUT: r = [(name, goggles.make(name, quick)[0], {})]
    elif name in soft.GOG: r = [(name, soft.GOG[name]().done(not quick), {})]
    elif name in FACES: m, e, P = faces.face(name[5:]); mt = {'FACE': {**paint_mat('Face', P), 'ao': True}}; r = [(name, m, mt), (name.replace('face', 'ears'), e, mt)]
    else: raise SystemExit(f'unknown item {name}; known: {" ".join(NAMES)}')
    print(', '.join(f'{n} {m.tris} tris' for n, m, _ in r), f'({time.time() - t:.1f} s)')
    return r


def standing(path=None, common=None):
    """The items of a finished file, for all that is not in the cache (GitHub bakes only the helmets that are asked for). -> {node: (mesh, its own materials)}; common: dict that takes the shared materials"""
    path = path or OUT; common = {} if common is None else common
    if not os.path.exists(path): return {}
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J, B = json.loads(b[20:20 + n]), b[28 + n:]; res, tex = {}, {}

    def arr(i): a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = {5121: '<u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[a['componentType']]; k = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)[a['type']]; q = np.frombuffer(B, t, a['count'] * k, v['byteOffset'] + a.get('byteOffset', 0)); return q.reshape(-1, k) if k > 1 else q

    def pic(d):
        i = J['textures'][d['index']]['extensions']['EXT_texture_webp']['source']
        if i not in tex: v = J['bufferViews'][J['images'][i]['bufferView']]; t = tex[i] = Tex(Image.new('RGB', (1, 1)), name=J['images'][i].get('name', '')); t._b = B[v['byteOffset']:v['byteOffset'] + v['byteLength']]; t.repeat = J['samplers'][J['textures'][d['index']]['sampler']]['wrapS'] == 10497
        return tex[i]
    for nd in J['nodes']:
        me, own = Mesh(), {}; o = 0
        for p in J['meshes'][nd['mesh']]['primitives']:
            m = J['materials'][p['material']]; q = m['pbrMetallicRoughness']; key = {'M_Black': 'BLACK', 'PAINT_Goggles': 'GOG', 'M_Lens': 'LENS'}.get(m['name'])
            sh = bool(key); key = key or f"{m['name']}:{nd['name']}"; (common if sh else own)[key] = dict(name=m['name'], map=pic(q['baseColorTexture']), **(dict(orm=pic(q['metallicRoughnessTexture'])) if 'metallicRoughnessTexture' in q else {}), rough=q.get('roughnessFactor', 1), metal=q.get('metallicFactor', 1), ao='occlusionTexture' in m, **(dict(normal=pic(m['normalTexture'])) if 'normalTexture' in m else {}))
            a = p['attributes']; me.add(arr(a['POSITION']).astype(float) * 1000, arr(a['NORMAL']).astype(float), arr(p['indices']).reshape(-1, 3).astype(int), key, arr(a['TEXCOORD_0']).astype(float)); k = len(a) and len(arr(a['POSITION'])); me.C[o:o + k] = arr(a['COLOR_0'])[:, :3] / 255.0; o += k
        res[nd['name']] = me, own
    return res


def load(names):
    items, mats = {}, dict(shared()); old = standing() if any(not os.path.exists(os.path.join(CACHE, n + '.pkl')) for n in names) else {}
    for n in names:
        if n in old and not os.path.exists(os.path.join(CACHE, n + '.pkl')): items[n], own = old[n]; mats.update(own); continue
        P, N, U, C, F, M, T, m = pickle.load(open(os.path.join(CACHE, n + '.pkl'), 'rb')); me = Mesh(); me.P, me.N, me.UV, me.C, me.F, me.M, me.T = P, N, U, C, F, M, T; items[n] = me; mats.update(m)
    return items, mats


def merge(files):
    """merge a.glb b.glb:helmet_hafif,helmet_enduro …: the first file as it is, from the others only the items named (a helmet with its strap). Pictures stay byte for byte."""
    common = {}; got = standing(files[0], common)
    for f in files[1:]:
        p, names = f.split(':'); q = standing(p)
        for n in names.split(','): got.update({k: q[k] for k in ([n, STRAP(n)] if n in HELMETS else [n])})
    mats = dict(common); [mats.update(own) for _, own in got.values()]; f = tempfile.mktemp(suffix='.glb', dir=os.path.dirname(OUT)); r = write_glb(f, {n: got[n][0] for n in ORDER if n in got}, mats, extra=EXTRA); os.replace(f, OUT); table(r)


def table(r):
    print(f'\n{"node":16s} {"tris":>5s} {"draws":>5s}  {"size x y z (mm)":17s} materials')
    for n, x in r.items(): print(f'{n:16s} {x["tris"]:5d} {x["draws"]:5d}  {" x ".join(map(str, x["size"])):17s} ' + ', '.join(f'{k} {v}' for k, v in x['mats'].items()))
    print(f'{OUT}: {os.path.getsize(OUT) / 1e6:.2f} MB, {len(r)} items, {sum(x["tris"] for x in r.values())} triangles')


def pack():
    miss = [n for n in ORDER if not os.path.exists(os.path.join(CACHE, n + '.pkl')) and n not in standing()]
    if miss: raise SystemExit('not built yet: ' + ' '.join(miss))
    items, mats = load(ORDER); f = tempfile.mktemp(suffix='.glb', dir=os.path.dirname(OUT)); r = write_glb(f, items, mats, extra=EXTRA); os.replace(f, OUT); table(r)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; quick = '--quick' in sys.argv; only = quick or '--only' in sys.argv; os.makedirs(CACHE, exist_ok=True)
    if not a: raise SystemExit(__doc__)
    if a[0] == 'merge': return merge(a[1:])
    for n in (NAMES if a == ['all'] else [] if a == ['pack'] else a):
        for item, me, mats in build(n, quick):
            soft_uv(me); me.M = [f'{x}:{n}' if x in mats else x for x in me.M]; mats = encoded({f'{k}:{n}': v for k, v in mats.items()})
            pickle.dump((me.P, me.N, me.UV, me.C, me.F, me.M, me.T, mats), open(os.path.join(CACHE, item + '.pkl'), 'wb'))
            if only: os.makedirs(TMP, exist_ok=True); print(' ', write_glb(os.path.join(TMP, item + '.glb'), {item: me}, {**shared(), **mats}, extra=EXTRA)[item])
    if not only: pack()


if __name__ == '__main__': main()
