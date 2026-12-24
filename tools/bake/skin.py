"""What every face of the scenery is made of (plaster, cut stone, boards …) and how its grain runs: → assets/models/skin.bin, read by src/render/skin.js, which lays
fine structure over everything that is near the camera (the baked pictures hold only 40 to 90 points per metre).

    python tools/bake/skin.py build [kit …]     builds the meshes of the kits without baking them (BAKE_SEEN=skin, see bake()) → tmp/skin/<kit>/<model>.npz
    python tools/bake/skin.py join [kit …]      finds for every triangle of the finished .glb the face it came from → assets/models/skin.bin
    python tools/bake/skin.py all [kit …]       both; bash tools/make.sh skin all
A kit whose .glb is newer than the file still works: src/render/skin.js then guesses from colours and directions, model by model.

skin.bin: uint32 length of the head · head as JSON: { "kit_balat": { "house_a/0": [triangles, points, check number of the index list, first run, runs] … } … } · runs as pairs of
uint16: code, number of triangles. Code: class (4 bits) | strength (2 bits: STRONG) | direction of the grain (5 + 5 bits, see code()).
"""
import json, os, re, struct, subprocess, sys, time, zlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); WORK = os.path.join(ROOT, 'tmp', 'skin'); OUT = os.path.join(ROOT, 'assets', 'models', 'skin.bin')
# The classes; their numbers are the layers of assets/tiles/skin.webp (tools/bake/skins.py). 0: nothing is laid over it
KINDS = ['none', 'plaster', 'cut', 'rubble', 'tuff', 'brick', 'wood', 'paintwood', 'paint', 'rust', 'concrete', 'cloth', 'bark', 'earth', 'leaf']

STRONG = [.45, .7, 1.0, 1.4]
# maker of the material (module.function; kit_ and the kit's own name are left out) → class, strength 0 … 3, how the grain runs: u or v = along that axis of the face, U or V = along uv, a = as its
# maker says (along=…), - = no grain. The innermost maker that is found here counts (chain())
TABLE = """
plaster   2 -  surf.plaster balat.render balat.house_ruin galata.roof_gable_8 kapadokya_cliffs._lime street_race._chipped
plaster   1 -  mardin_parts.screed side_roofs.earth_roof kapadokya_things_props.soot mardin_left.limewash tileroof.lime
cut       2 -  surf.stone mardin_parts.ashlar mardin_parts.hewn mardin_left.tooled mardin.sunny mardin.inlay galata.almas balat.banded karadeniz_mats.dressed karadeniz_ride.flags surf.cobble
cut       1 -  mardin_parts.carved mardin_parts.grooved galata.carved kapadokya_rides.flags street_things.marble
rubble    2 -  karadeniz_mats.rubble street_walls.quarry galata.tree_bed uludag_rocks.granite karadeniz_land.gorge kapadokya_rock.basalt mardin_parts.cliffstone gate.rustic uludag_rocks.slabrock uludag_stone.gneiss
rubble    1 -  karadeniz_mats.dolma karadeniz_green_plants.wetstone kapadokya_things_props.basalt
tuff      2 -  kapadokya_rock.tuff kapadokya_things_props.tuffstone kapadokya_cliffs.ochre kapadokya_parts._orn
brick     2 -  surf.brick balat.oldbrick balat.clay liman.uvbrick surf.rooftiles galata.clay karadeniz_mats.clay karadeniz_mats.tilecap galata.pavers side_roofs.decktiles tileroof.caps tileroof.tiles old_walls.clinker
brick     0 -  mardin_parts.terracotta kapadokya_things_pots.clay
wood      2 a  surf.wood karadeniz_mats.planks karadeniz_mats.fret
wood      2 U  street_parts.timber karadeniz_mats.chest karadeniz_mats.deckwood kapadokya_things_stage.deckwood uludag_wood.hewn kapadokya_things_props.planked uludag_houses.logwall uludag_wood.peeled uludag_wood.logskin
wood      1 U  liman.ply liman.edgeply kapadokya_things_stage.bentwood play._slats balat._slats karadeniz_green_things.staves
wood      2 V  karadeniz_mats.hartama uludag_houses.shingle uludag_green.deadwood kapadokya_things_pots.deadbark uludag_stone.torn
paintwood 2 a  surf.paintwood balat.paint galata.p_kicker
paintwood 2 u  balat.siding
paint     2 -  surf.metal liman.paint liman.roofsheet galata.sheetmetal galata.scales liman.hullpaint play.barrel street_things.castiron side_roofs.seams liman.tread balat_edge.oldpaint
paint     1 -  liman.casting liman.turbine balat.rollup port.boxes port.clad galata.roller_art street_parts.carpaint
paint     0 -  surf.flat street_parts.plain street_autos.rimdisc mardin_parts.shiny port.shifted port.untinted
rust      2 -  karadeniz_mats.tin galata.tinsheet
rust      1 -  street_event.ballast balat.plate tileroof.corrugated old_walls.tin
concrete  2 -  surf.concrete street_walls.castin surf.asphalt galata.roofdeck port.ground street_race.felt
concrete  1 -  balat.tile_floor
cloth     2 U  street_things.sackcloth street_event.sackcloth karadeniz_mats.jute karadeniz_mats.check street_things.canopy
cloth     1 U  surf.cloth street_event.pennon uludag_wood.rag street_parts.cloth street_parts.kilim karadeniz_houses.kilim kapadokya_things_props.rug kapadokya_things_balloon.nylon kapadokya_things_balloon.nomex kapadokya_things_stage.cloth_lying karadeniz_green_things.weave liman.bagmat street_race.finish_arch street_parts.rush tileroof.sheeting
bark      2 V  street_green.bark mardin_props.bark uludag_green.bark_fir kapadokya_things_green.wood uludag_stone.bark
bark      2 U  play.bark_lying uludag_wood.barkskin
bark      0 V  street_green.bark_plane
earth     2 -  kapadokya_rock.soil uludag_rocks.earth street_green.soil uludag_wood.sod uludag_wood.rootearth kapadokya_things_green.earth street_walls.bed
leaf      2 -  galata.leafmass mardin_parts.leafmass balat.hedge karadeniz_mats.spray street_green.deep uludag_green.deepneedles
leaf      1 -  karadeniz_mats.tealeaves karadeniz_green_things.tealeaves karadeniz_mats.geranium
"""
# Nothing is laid over these: glass, lamps, signs, water, flames, skin and fur, fruit, single leaves, scenery that only stands far away
NOTHING = """tileroof.panel old_walls.underfloor uludag_stone.honey uludag_trees.fungus surf.glass surf.printed surf.leaf galata.night_glass galata.far_glass galata.cityface galata.shine galata.bulbglass galata.mosaic_glass galata.graffiti galata.tiled galata.p_solar galata.p_skylight galata.letters galata.galata_g
kapadokya_cliffs.far_wall kapadokya_cliffs.far_green kapadokya_parts.dark kapadokya_parts.glow kapadokya_things_balloon.lining kapadokya_things_balloon.flame kapadokya_things_balloon.coil kapadokya_things_balloon.woven
kapadokya_things_folk.lookup kapadokya_things_pots.platemat kapadokya_things_pots.straw kapadokya_things_pots.pumpkinskin kapadokya_things_pots.berries kapadokya_things_props._spiral kapadokya_things_props.etched
kapadokya_things_props.embers kapadokya_things_props._logend kapadokya_things_props.board kapadokya_things_stage.bulb kapadokya_things_stage.valance karadeniz_green_things.leafmat karadeniz_green_things.hamsi
karadeniz_green_things.fish_crates karadeniz_green_things.kernels karadeniz_land.bed karadeniz_land.pool karadeniz_land.tea_slope karadeniz_land.canopy karadeniz_mats.water karadeniz_mats.frond karadeniz_mats.logs
karadeniz_mats.maize karadeniz_mats.chili karadeniz_mats.sash karadeniz_mats.barred karadeniz_mats.twist karadeniz_mats.lash karadeniz_mats.fall_ karadeniz_mats.race karadeniz_mats.ears karadeniz_ride.straw
liman.strand liman.treadrubber liman.cabglass liman.panes liman.netmat liman.fishbox liman.p_traffic balat.heap balat.fur balat.pole balat.house_b mardin_parts.ribbed mardin_parts.mosaic mardin_parts.stacked_wood mardin_props.fur
mardin_props.far_wall mardin_props.grove play.melonskin play.melonflesh port.windows street_green.twigs street_parts.shine street_parts.rubber street_parts.lens street_parts.headlamp street_parts.lampglass street_parts.wicker
street_parts.fruit street_parts.crust street_parts.cabin street_race.straw street_race.tyrepaint street_things.corn street_things._bookcloth street_things.enamel street_things.bagskin street_things.cardboard street_things.fur
street_things.embossed street_things.straw street_things.chain street_event.camlock uludag_wood.lashing uludag_houses.spring_fountain uludag_rocks.rings balat.Panel.mat galata.Panel.mat galata.sg_firin galata.sg_berber""".split()
# a maker that is new: by the name of the material
NAMES = [('none', 0, '-', r'glass|lamp|light|bulb|sign|print|letter|fur|fruit|water|flame|leaf$|flower|fish|bread|face|skin'), ('bark', 2, 'V', r'bark|trunk'), ('leaf', 2, '-', r'ivy|hedge|bush|crown|deep'), ('brick', 2, '-', r'brick|tile|clay|terra|ctop'), ('rust', 1, '-', r'roof'),
         ('wood', 2, 'U', r'wood|plank|timber|board|beam|deck|log'), ('paintwood', 1, 'U', r'door|sash|shutter|trim'), ('cut', 2, '-', r'stone|marble|kerb|ashlar'), ('rubble', 2, '-', r'rock|cliff|rubble'), ('plaster', 2, '-', r'wall|render|plaster'), ('rust', 1, '-', r'rust|tin'), ('paint', 1, '-', r'iron|steel|metal|zinc|pipe|rail'), ('cloth', 1, 'U', r'cloth|canvas|sack|rug')]


# models that are made in another way (trees from cards, people): by the name of the model
MODELS = [('none', 0, '-', r'_far$|picker|player|horon|group|cow|sheep|goat|people|crowd|dancer|balloon'), ('rubble', 2, '-', r'moss|boulder|rocks|stones|_wall$'), ('leaf', 2, '-', r'^tea_row|hedge'), ('earth', 1, '-', r'patch|_bed$|butterbur'),
          ('bark', 2, 'up', r'tree|olive|pomegranate|^fir|beech|snag|poplar|pear|alder|chestnut|hazel|vine|wisteria|shrub|bush|rhodo|berry')]


def table():
    o = {n: ('none', 0, '-') for n in NOTHING}
    for l in TABLE.strip().split('\n'):
        k, st, g, *n = l.split(); assert k in KINDS, l; o.update({q: (k, int(st), g) for q in n})
    return o


LOOKS = ['balat', 'istanbul', 'mardin', 'liman', 'uludag', 'kapadokya', 'karadeniz']
# How every kit is built: program and its arguments (never without --out: some would write over the finished kit)
HAVE = lambda k: os.path.exists(os.path.join(ROOT, 'assets', 'models', k + '.glb'))
PROGRAMS = {'kit_balat': ['kit_balat.py'], 'kit_galata': ['kit_galata.py', '--cache', '@'], 'kit_mardin': ['kit_mardin.py', '--cache', '@'], 'kit_liman': ['kit_liman.py', '--only'], 'kit_port': ['kit_port.py', '--only', '--parts', '@'], 'kit_uludag': ['kit_uludag.py', '--cache', '@'],
            'kit_kapadokya': ['kit_kapadokya.py', '--cache', '@'], 'kit_kapadokya_things': ['kit_kapadokya_things.py', '--cache', '@'], 'kit_karadeniz': ['kit_karadeniz.py', '--cache', '@'], 'kit_karadeniz_green': ['kit_karadeniz_green.py', '--cache', '@'],
            **{f'kit_{k}_{l}': [f'kit_{k}.py', '--look', l, *(['--bake', '--cache', '@'] if k == 'street' else [])] for k in ('street', 'play', 'gate') for l in LOOKS}}; PROGRAMS = {k: v for k, v in PROGRAMS.items() if HAVE(k)}


# ---------------------------------------------------------------------------------------------------- 1. the meshes
def chain(m, depth=0):
    """The makers of a material, the outermost first: ['kit_liman.over', 'surf.concrete']."""
    f = m.f; o = [f"{f.__module__}.{f.__qualname__.split('.<locals>')[0]}"]; free = dict(zip(f.__code__.co_freevars, [c.cell_contents if _full(c) else None for c in f.__closure__ or ()]))
    if depth < 5:
        for k in ('m', 'base', 'old', 'mat', 'g', 'a', 'M0'):
            if type(free.get(k)).__name__ == 'Mat': return o + chain(free[k], depth + 1)
        for v in free.values():
            if type(v).__name__ == 'Mat': return o + chain(v, depth + 1)
    return o


def _full(c):
    try: c.cell_contents; return True
    except ValueError: return False


def closure(m, name, depth=0):
    """Value of a free variable in the function of the material or of the one it is made from."""
    f = m.f; free = dict(zip(f.__code__.co_freevars, [c.cell_contents if _full(c) else None for c in f.__closure__ or ()]))
    if name in free: return free[name]
    if depth < 5:
        for v in free.values():
            if type(v).__name__ == 'Mat' and (r := closure(v, name, depth + 1)) is not None: return r
    return None


def simple(m, depth=0):
    """What its maker was told (along, paint, rust …), as far as these are simple values."""
    f = m.f; o = {}
    for k, c in zip(f.__code__.co_freevars, f.__closure__ or ()):
        if not _full(c): continue
        v = c.cell_contents
        if type(v).__name__ == 'Mat' and depth < 5: o = {**simple(v, depth + 1), **o}
        elif v is None or isinstance(v, (str, int, float, bool)): o[k] = str(v)[:24]
    return o


def keep(m, parts):
    """Called by bake() instead of the baking: stores the faces of every model."""
    kit = os.environ.get('SKIN_KIT', 'kit'); d = os.path.join(WORK, kit); os.makedirs(d, exist_ok=True); names = getattr(m, 'names', None) or [m.name]; part = m.part if getattr(m, 'names', None) else np.zeros(len(m.tri), int); T = m.V[m.tri]
    info = [dict(name=x.name, made=chain(x), along=str(closure(x, 'along')), avg=[round(float(v), 4) for v in np.ravel(x.avg)[:3]], rough=float(x.rough), metal=float(x.metal), soft=float(x.soft), cut=bool(x.cut), coat=float(x.coat), free=simple(x)) for x in m.mats]
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; u1, u2 = m.uv[:, 1] - m.uv[:, 0], m.uv[:, 2] - m.uv[:, 0]; det = u1[:, 0] * u2[:, 1] - u2[:, 0] * u1[:, 1]; ok = np.abs(det) > 1e-9; s = np.where(ok, det, 1)[:, None]; du = np.where(ok[:, None], (e1 * u2[:, 1:] - e2 * u1[:, 1:]) / s, 0); dv = np.where(ok[:, None], (e2 * u1[:, :1] - e1 * u2[:, :1]) / s, 0)
    # the longest side of the whole face
    E = np.stack([T[:, 1] - T[:, 0], T[:, 2] - T[:, 1], T[:, 0] - T[:, 2]], 1); L = np.linalg.norm(E, axis=2); k = L.argmax(1); long = E[np.arange(len(T)), k]
    for i, n in enumerate(names):
        w = part == i
        if not w.any(): continue
        o = np.zeros(3) if parts is None else np.asarray(parts[np.nonzero(w)[0][0]], float)
        np.savez_compressed(os.path.join(d, n + '.npz'), T=(T[w] - o).astype(np.float32), mat=m.mat[w].astype(np.int16), du=du[w].astype(np.float32), dv=dv[w].astype(np.float32), long=long[w].astype(np.float32), info=json.dumps(info))
    from bake import Mesh
    q = object.__new__(Mesh); q.__dict__.update(m.__dict__); q.rgba = np.ones((8, 8, 4), np.float32); q.at = np.zeros((len(m.tri), 3, 2)); q.uvt = q.at.copy(); q.cut = False; q.dens = 1.0; q.size = (8, 8); return q


def build(kits):
    """Runs the generators, two or three at the same time (SKIN_JOBS=…). A set that fails costs only its own models"""
    from concurrent.futures import ThreadPoolExecutor
    here = os.path.dirname(os.path.abspath(__file__)); hub = bool(os.environ.get('GITHUB_ACTIONS'))

    def one(k):
        t = time.time(); c = os.path.join(WORK, 'cache', k); d = os.path.join(WORK, k); os.makedirs(c, exist_ok=True); a = PROGRAMS[k]; cmd = [sys.executable, '-W', 'ignore', os.path.join(here, a[0]), *[c if x == '@' else x for x in a[1:]], '--out', os.path.join(c, 'kit.glb')]
        r = subprocess.run(cmd, cwd=ROOT, env={**os.environ, 'BAKE_SEEN': 'skin', 'SKIN_KIT': k}, capture_output=True, text=True); n = len([f for f in os.listdir(d) if os.path.getmtime(os.path.join(d, f)) > t - 2]) if os.path.isdir(d) else 0; subprocess.run(['rm', '-rf', c])
        err = [l for l in (r.stdout + r.stderr).split('\n') if re.search(r'Error|FAILED', l) and 'kit.glb' not in l]          # (kit.glb: there is no finished kit to put together, nothing was baked)
        print(f'{k}: {n} models, {time.time() - t:.0f} s' + (f'; {err[:3]}' if err else ''), flush=True); return n
    with ThreadPoolExecutor(int(os.environ.get('SKIN_JOBS', 3 if hub else 1))) as E: n = list(E.map(one, sorted(kits, key=lambda k: k not in ('kit_kapadokya_things', 'kit_karadeniz_green'))))
    return n


# ---------------------------------------------------------------------------------------------------- 2. the finished models
def glb(path):
    """→ {model/number: (corners (n, 3, 3) in metres in the axes of the bakery, index list, points, cut-out?)}, numbered like partsOf() in src/render/kits.js"""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + n]); D = b[28 + n:]; K = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}; C = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4); out = {}; num = {}

    def acc(i):
        a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = np.dtype(K[a['componentType']]); c = C[a['type']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); r = np.ndarray((a['count'], c), t, D, o, (v.get('byteStride') or t.itemsize * c, t.itemsize)).copy()
        return r.astype(np.float64) / {'i1': 127, 'u1': 255, '<i2': 32767, '<u2': 65535}[K[a['componentType']]] if a.get('normalized') else r

    def walk(i, M, top):
        d = J['nodes'][i]; q = np.eye(4)
        if 'matrix' in d: q = np.array(d['matrix'], float).reshape(4, 4).T
        else: x, y, z, w = d.get('rotation', (0, 0, 0, 1)); q[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(d.get('scale', (1, 1, 1))); q[:3, 3] = d.get('translation', (0, 0, 0))
        M = M @ q; top = top or d.get('name')
        for p in J['meshes'][d['mesh']]['primitives'] if 'mesh' in d else ():
            V = acc(p['attributes']['POSITION']).astype(np.float64) @ M[:3, :3].T + M[:3, 3]; I = acc(p['indices']).ravel().astype(np.int64); T = V[I.reshape(-1, 3)]; k = num.get(top, 0); num[top] = k + 1; out[f'{top}/{k}'] = (np.stack([T[..., 0], -T[..., 2], T[..., 1]], -1), I, len(V), J['materials'][p['material']]['name'].startswith('BA_'))
        for c in d.get('children', ()): walk(c, M, top)
    for i in J['scenes'][J.get('scene', 0)]['nodes']: walk(i, np.eye(4), None)
    return out


def check(I):
    """The same number as check() in src/render/skin.js"""
    h = 0
    for v in I[::7].tolist(): h = (h * 31 + v) & 0xffffffff
    return h


def normals(T): n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1); return n / np.maximum(a, 1e-12)[:, None], a / 2


def code(kind, strong, g):
    """g: directions (n, 3) in the axes of the bakery, 0 = none. A line has no front and back: the half of an octahedron, laid flat, 31 x 31 steps; the axes themselves are exact"""
    g = np.column_stack([g[:, 0], g[:, 2], -g[:, 1]]); L = np.abs(g).sum(1); g = g / np.maximum(L, 1e-9)[:, None]; g = np.where((g[:, 2] < 0)[:, None], -g, g); q = np.round(g[:, :2] * 15).astype(int) + 15; d = np.where(L > 1e-6, q[:, 0] + q[:, 1] * 32, 0); return kind | strong << 4 | d << 6          # (game axes; 0: no direction, since no step of the diamond lies in that corner)


def source(kit, name, tab, lost):
    """Faces of a model as they were built: corners, normals, areas, codes"""
    f = os.path.join(WORK, kit, name + '.npz')
    if not os.path.exists(f):
        for kind, strong, g, r in MODELS:
            if re.search(r, name): return KINDS.index(kind) and int(code(KINDS.index(kind), strong, np.array([[0., 0, g == 'up']]))[0])
        return None
    z = np.load(f); info = json.loads(str(z['info'])); T = z['T'].astype(np.float64); n, a = normals(T); own = re.sub(r'^kit_', '', kit); own = re.sub(r'_(' + '|'.join(LOOKS) + ')$', '', own); C = np.zeros(len(T), int)
    flat = np.abs(n[:, 2]) > .995; tu = np.column_stack([-n[:, 1], n[:, 0], 0 * n[:, 0]]); tu = np.where(flat[:, None], (1., 0, 0), tu / np.maximum(np.linalg.norm(tu, axis=1), 1e-9)[:, None]); tv = np.cross(n, tu)          # (as in surf.Q)
    for i, m in enumerate(info):
        k = np.nonzero(z['mat'] == i)[0]
        if not len(k): continue
        made = [re.sub(r'^kit_', '', q.replace('__main__.', own + '.')) for q in m['made']]; hit = next((tab[q] for q in made[::-1] if q in tab), None)
        if hit is None: hit = next(((c, s, g) for c, s, g, r in NAMES if re.search(r, m['name'])), ('paint', 0, '-') if m['rough'] < .5 else ('concrete', 0, '-')); lost['>'.join(made)] = (hit[0], m['name'])
        kind, strong, g = hit
        if m['name'].startswith('bark'): kind, strong, g = 'bark', max(strong, 1), 'V'                      # (the carved copies of trees: one maker for bark and leaves)
        free = m.get('free', {})
        if kind == 'wood' and free.get('paint') not in (None, 'None', '', 'False'): kind = 'paintwood'
        if made[-1] == 'surf.metal' and float(free.get('rust', 0) or 0) >= .6: kind = 'rust'
        if g == 'a': g = {'u': 'u', 'v': 'v'}.get(m['along'], 'l')
        d = {'u': tu, 'v': tv, 'U': z['du'], 'V': z['dv'], 'l': z['long'], '-': np.zeros((len(T), 3))}[g][k].astype(float)
        if g in 'UV': none = np.linalg.norm(d, axis=1) < 1e-9; d[none] = z['long'][k][none]
        C[k] = code(KINDS.index(kind), strong, d) if kind != 'none' else 0
    return T, n, a, C


def match(T, src):
    """Codes for the triangles T of a finished model: the face they came from, or the nearest one that faces the same (or, behind walls that were closed later, the opposite) way. −1: none"""
    from scipy.spatial import cKDTree
    S, sn, sa, C = src; n, a = normals(T); c = T.mean(1); d, i = cKDTree(np.column_stack([S.mean(1), sn * .05])).query(np.column_stack([c, n * .05])); out = np.where(d < .012, C[i], -1); k = np.nonzero(out < 0)[0]
    if len(k):
        r = np.random.default_rng(1); m = np.minimum(np.ceil(sa * 60).astype(int), 600); j = np.repeat(np.arange(len(S)), m); u, v = r.random(len(j)), r.random(len(j)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]; P = np.concatenate([S.mean(1), S[j, 0] + (S[j, 1] - S[j, 0]) * u[:, None] + (S[j, 2] - S[j, 0]) * v[:, None]]); j = np.concatenate([np.arange(len(S)), j])
        q = min(24, len(P)); d, i = cKDTree(P).query(c[k], k=q); d, i = d.reshape(len(k), q), j[i.reshape(len(k), q)]; e = d + .6 * (1 - np.abs((sn[i] * n[k][:, None]).sum(2))); b = e.argmin(1); w = np.arange(len(k)); out[k] = np.where(e[w, b] < .4, C[i[w, b]], -1)
    return out


def join(kits):
    tab = table(); lost = {}; old = {}; data = {}; D0 = np.zeros((0, 2), np.uint16)
    if os.path.exists(OUT):
        b = open(OUT, 'rb').read(); n = struct.unpack('<I', b[:4])[0]; old = json.loads(b[4:4 + n]); D0 = np.frombuffer(b[4 + n:], np.uint16).reshape(-1, 2)
    head = {}; runs = []; at = 0; new = KINDS.index('concrete')
    for kit in PROGRAMS:
        if kit not in kits or not os.path.isdir(os.path.join(WORK, kit)):
            for k, e in old.get(kit, {}).items(): head.setdefault(kit, {})[k] = [*e[:3], at, e[4]]; runs.append(D0[e[3]:e[3] + e[4]]); at += e[4]
            if kit in kits: print(kit, ': not built, its old lines stay', flush=True)
            continue
        t = time.time(); A = B = U = 0.
        for k, (T, I, nv, cut) in glb(os.path.join(ROOT, 'assets', 'models', kit + '.glb')).items():
            if cut: continue
            s = source(kit, k.rsplit('/', 1)[0], tab, lost); area = normals(T)[1]; q = match(T, s) if isinstance(s, tuple) else np.full(len(T), -1 if s is None else s); A += area.sum(); U += area[q < 0].sum(); q = np.where(q < 0, new | 1 << 4, q); B += area[(q & 15) == 0].sum()          # (not found: something grainy)
            if not (q & 15).any(): head.setdefault(kit, {})[k] = [len(T), nv, check(I), 0, 0]; continue
            j = np.concatenate([[0], np.nonzero(np.diff(q))[0] + 1, [len(q)]]); L = np.diff(j); r = [(int(q[x]), 65535) for x, l in zip(j, L) for _ in range(0)]; r = []
            for x, l in zip(j[:-1].tolist(), L.tolist()):
                while l > 65535: r.append((int(q[x]), 65535)); l -= 65535
                r.append((int(q[x]), l))
            r = np.array(r, np.uint16); head.setdefault(kit, {})[k] = [len(T), nv, check(I), at, len(r)]; runs.append(r); at += len(r)
        print(f'{kit}: {A:.0f} m², {U / A * 100:.1f} % not found, {B / A * 100:.0f} % without structure, {time.time() - t:.0f} s', flush=True)
    b = json.dumps(head, separators=(',', ':')).encode(); b += b' ' * (-(len(b) + 4) % 4); open(OUT, 'wb').write(struct.pack('<I', len(b)) + b + (np.concatenate(runs) if runs else D0).astype('<u2').tobytes()); print(f'{OUT}: {os.path.getsize(OUT) / 1024:.0f} KB, {at} runs')
    if lost: print('makers that TABLE does not know (guessed from the name of the material):', *[f'{k} → {v[0]} ({v[1]})' for k, v in sorted(lost.items())], sep='\n  ')


if __name__ == '__main__':
    what, kits = sys.argv[1], [k if k.startswith('kit_') else 'kit_' + k for k in sys.argv[2:] if k != 'all'] or list(PROGRAMS)
    if what in ('build', 'all'): build(kits)
    if what in ('join', 'all'): join(kits)
