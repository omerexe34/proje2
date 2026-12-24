"""Where the small animals sit in the models of the kits (cats, gulls, doves, pigeons, a stork; cow, sheep, donkey and sea gulls are models of their own): src/render/animals.js, boxes round them.
kits.js simplifies them by themselves in the light versions of a model: there a wall may move by seven centimetres, and a cat's head is not larger than that.

  python tools/bake/animals.py [balat galata street mardin liman kapadokya]      builds the models of these kits without baking (half a minute each), looks for the animals in the finished files (metres of the
                                                                                 model: x along the street, y up, z towards it) and writes their lines anew; the lines of the other kits stay"""
import glob, importlib, inspect, json, os, re, struct, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[1:1] = [ROOT + '/tools/blender', ROOT + '/tools/human']
import numpy as np

KIND = ('cat', 'gull', 'dove', 'pigeon', 'stork'); OUT = ROOT + '/src/render/animals.js'; LOG = []
OWN = {'karadeniz_green': ('cow', 'sheep', 'sheep_b'), 'mardin': ('donkey',), 'liman': ('seagull', 'seagull_b')}
MODS = ('kit_balat', 'kit_balat_low', 'kit_balat_edge', 'kit_side_roofs', 'kit_galata', 'kit_street_things', 'kit_street_wares', 'kit_street_walls', 'kit_mardin_parts', 'kit_mardin_life', 'kit_mardin', 'kit_liman', 'kit_kapadokya_rides')


def watched(f):
    def g(b, *a, **k):
        n = len(b.v); r = f(b, *a, **k); P = np.asarray(b.v[n:], float)
        if len(P): LOG.append((P.min(0), P.max(0)))
        return r
    g.watched = 1; return g


def models(M, kit):
    """(name, function that builds it) of one kit"""
    T = lambda m, *names: [(n, f) for d in names for n, q in getattr(M[m], d, {}).items() for f in (q if isinstance(q, (tuple, list)) else [q]) if callable(f)]
    if kit == 'balat': return T('kit_balat', 'PROPS')
    if kit == 'galata': return T('kit_galata', 'ROOFS', 'HOUSES', 'SHARED', 'SPARE')
    if kit == 'mardin': return T('kit_mardin', 'MODELS')
    if kit == 'kapadokya': return T('kit_kapadokya_rides', 'PROPS')
    if kit == 'liman': return T('kit_liman', 'PROPS')
    return [(n, f) for m in ('kit_street_things', 'kit_street_wares') for n, f in inspect.getmembers(M[m], inspect.isfunction) if f.__module__ == m and len(q := inspect.signature(f).parameters) and next(iter(q)) == 'name' and all(p.default is not p.empty for p in q.values())]


def boxes(path):
    """name → (points of all its parts in metres, triangles) of a finished kit"""
    CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}; b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); B = b[28 + n:]
    def acc(i, w):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = np.dtype(CT[a['componentType']]); st = v.get('byteStride') or w * t.itemsize; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); r = np.frombuffer(B, np.uint8, st * (a['count'] - 1) + w * t.itemsize, o); r = np.lib.stride_tricks.as_strided(r, (a['count'], w * t.itemsize), (st, 1)).copy().view(t).reshape(a['count'], w); return r / float(np.iinfo(t).max) if a.get('normalized') and t.kind in 'iu' else r
    up = {c: i for i, x in enumerate(j['nodes']) for c in x.get('children', [])}; out = {}
    for i, x in enumerate(j['nodes']):
        if 'mesh' not in x: continue
        M, k = np.eye(4), i
        while k is not None: q = j['nodes'][k]; m = np.eye(4); m[:3, :3] = np.diag(q.get('scale', [1, 1, 1])); m[:3, 3] = q.get('translation', [0, 0, 0]); M = m @ M; k = up.get(k)
        for p in j['meshes'][x['mesh']]['primitives']: P = acc(p['attributes']['POSITION'], 3).astype(float) @ M[:3, :3].T + M[:3, 3]; out.setdefault(x['name'], []).append((P, acc(p['indices'], 1).reshape(-1, 3).astype(int)))
    return out


def main(want):
    old = json.loads(re.search(r'ANIMALS = (\{.*\});', open(OUT).read(), re.S)[1]) if os.path.exists(OUT) else {}; M = {}; os.environ.setdefault('BAKE_SEEN', 'probe')
    for m in MODS: M[m] = importlib.import_module(m)
    for m in [m for m in sys.modules.values() if getattr(m, '__name__', '').startswith('kit_')]:
        for n in KIND:
            f = getattr(m, n, None)
            if inspect.isfunction(f) and not hasattr(f, 'watched') and next(iter(inspect.signature(f).parameters), '') == 'b': setattr(m, n, watched(f))
    for kit in want:
        got = {}
        for n, f in models(M, kit):
            LOG.clear()
            try: f()
            except Exception as e: print('  ', n, repr(e)[:100])
            if LOG: got[n] = got.get(n, []) + [((lo + hi) / 2, (hi - lo) / 2 + .012) for lo, hi in LOG]
        for path in sorted(glob.glob(f'{ROOT}/assets/models/kit_{"street_*" if kit == "street" else kit + "*"}.glb')):
            name = os.path.basename(path)[4:-4]; have = boxes(path); t = {}
            for n, parts in have.items():
                r = []
                for c, h in got.get(n, ()):
                    c, h = c[[0, 2, 1]] * [1, 1, -1], h[[0, 2, 1]]
                    if sum(int((np.abs(P - c) < h).all(1)[I].all(1).sum()) for P, I in parts) >= 8: r.append([round(float(x), 2) for x in (*c, *(h + .004))])
                if n in OWN.get(name, ()): P = np.concatenate([P for P, _ in parts]); lo, hi = P.min(0), P.max(0); r = [[round(float(x), 2) for x in (*(lo + hi) / 2, *(hi - lo) / 2 + .02)]]
                if r: t[n] = r
            old.pop(name, None); old.update({name: t} if t else {}); print(name, {n: len(r) for n, r in t.items()}, flush=True)
    lines = [f"  '{k}': {{\n" + ',\n'.join(f"    '{n}': {json.dumps(r, separators=(',', ':'))}" for n, r in t.items()) + '\n  }' for k, t in sorted(old.items())]
    with open(OUT, 'w') as f: f.write('// Small animals that are part of a model, made by tools/bake/animals.py: kit → model → boxes [x, y, z, half the length along x, y, z] in metres of the model. kits.js keeps them whole in the light versions\nexport const ANIMALS = ' + '{\n' + ',\n'.join(lines).replace("'", '"') + '\n};\n')


if __name__ == '__main__': main(sys.argv[1:] or ['balat', 'galata', 'street', 'mardin', 'liman', 'kapadokya', 'karadeniz'])
