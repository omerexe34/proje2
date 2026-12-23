"""Test pictures of the kit "karadeniz_green" from the finished GLB file, exactly as the game shows it (no light, only the baked pictures; mist and sky added).

    python tools/bake/kit_karadeniz_green_view.py out_folder [tea people things plants close]"""
import io, json, math, os, struct, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake as K
from bake import View, shoot
from look import ROOT, Look, tone

_r = range
K.range = lambda *a: _r(32) if a == (5,) else _r(*a)                             # looks through up to 32 cut-out cards
FILE = os.path.join(ROOT, 'assets', 'models', 'kit_karadeniz_green.glb')


class Piece: pass


def load(path):
    """GLB → {name: [parts]}; a part has V (corners, builder axes), at (texels), cut, key of the picture; second result: the pictures."""
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); o = 20 + n + 8; pics = {}

    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a['componentType']]; k = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4)[a['type']]; st = v.get('byteStride', 0) or k * np.dtype(t).itemsize; q = np.frombuffer(b, np.uint8, count=st * (a['count'] - 1) + k * np.dtype(t).itemsize, offset=o + v.get('byteOffset', 0) + a.get('byteOffset', 0)); q = np.lib.stride_tricks.as_strided(q, (a['count'], k * np.dtype(t).itemsize), (st, 1)); r = np.ascontiguousarray(q).view(t).reshape(a['count'], k); return r / float(np.iinfo(t).max) if a.get('normalized') else r
    def pic(m):
        t = j['materials'][m]['pbrMetallicRoughness']['baseColorTexture']['index']; t = j['textures'][t]; s = t.get('source', t.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))
        if s not in pics: v = j['bufferViews'][j['images'][s]['bufferView']]; pics[s] = np.asarray(Image.open(io.BytesIO(b[o + v['byteOffset']:o + v['byteOffset'] + v['byteLength']])).convert('RGBA'), np.float32) / 255
        return s
    out = {}
    for nd in j['nodes']:
        if 'mesh' not in nd: continue
        T, S = np.array(nd.get('translation', (0, 0, 0))), np.array(nd.get('scale', (1, 1, 1))); l = []
        for p in j['meshes'][nd['mesh']]['primitives']: P = acc(p['attributes']['POSITION'])[:, :3].astype(float); P = (P if j['accessors'][p['attributes']['POSITION']].get('normalized') else P) * S + T; V = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1); ix = acc(p['indices']).ravel(); uv = acc(p['attributes']['TEXCOORD_0']).astype(float); s = pic(p['material']); h, w = pics[s].shape[:2]; q = Piece(); q.V = V[ix].reshape(-1, 3, 3); q.at = (uv[ix] * [w, h]).reshape(-1, 3, 2); q.cut = j['materials'][p['material']]['name'].startswith('BA_'); q.key = s; l.append(q)
        out[nd['name']] = l; out[nd['name']][0].extras = nd.get('extras', {})
    return out, pics


class Stage:
    """Collects copies of models and draws them."""
    def __init__(s, path=FILE): s.M, s.pics = load(path); s.b = {}; s.look = Look('karadeniz')
    def clear(s): s.b = {}; return s
    def put(s, name, x=0, y=0, z=0, yaw=0, k=1.0, flip=False, roll=0, tint=None):
        c, q = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); R = np.array([[c, -q, 0], [q, c, 0], [0, 0, 1.0]]); a, d = math.cos(math.radians(roll)), math.sin(math.radians(roll)); R = R @ np.array([[1, 0, 0], [0, a, -d], [0, d, a]])
        for p in s.M[name]: V = p.V * [-1 if flip else 1, 1, 1] * k; V = V @ R.T + (x, y, z); s.b.setdefault((p.key, p.cut, None if tint is None else tuple(tint)), []).append((V if not flip or p.cut else V[:, ::-1], p.at if not flip or p.cut else p.at[:, ::-1]))
        return s
    def ground(s, f, x0, x1, y0, y1, step=.5, tile='', color='#4d5a2c', size=4.0, seed=3):
        """Ground with the height f(x, y), covered with a tile of the map or a plain noisy colour."""
        p = os.path.join(ROOT, 'assets/tiles/karadeniz', tile + '.webp')
        if tile and os.path.exists(p): im = np.asarray(Image.open(p).convert('RGBA'), np.float32).copy() / 255
        else: from noise import fbm; n = 256; yy, xx = np.mgrid[0:n, 0:n] / n; g = fbm(np.stack([np.cos(xx * 2 * math.pi) * 1.3, np.sin(xx * 2 * math.pi) * 1.3 + 3 * np.cos(yy * 2 * math.pi), np.sin(yy * 2 * math.pi) * 3], -1).reshape(-1, 3).astype(np.float32), 1.6, 4, .6, seed).reshape(n, n, 1); im = np.dstack([np.array([int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32) * (.62 + .76 * g), np.ones((n, n, 1), np.float32)]).astype(np.float32)
        im[..., 3] = 1; key = 'ground_' + (tile or color) + str(size); s.pics[key] = im; n = im.shape[0]; X, Y = np.arange(x0, x1, step), np.arange(y0, y1 - 1e-6, step); gx, gy = np.meshgrid(X, Y, indexing='ij'); gx, gy = gx.ravel(), gy.ravel(); c = np.stack([np.stack([gx + a * step, gy + b * step], 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))], 1); Z = f(c[..., 0], c[..., 1]); V = np.concatenate([c, Z[..., None]], 2); u0 = np.floor(gx / size) * size; v0 = np.floor(gy / size) * size; A = np.stack([(c[..., 0] - u0[:, None]) / size * n, n - (c[..., 1] - v0[:, None]) / size * n], -1)
        s.b.setdefault((key, False, None), []).append((np.concatenate([V[:, [0, 1, 2]], V[:, [0, 2, 3]]]), np.concatenate([A[:, [0, 1, 2]], A[:, [0, 2, 3]]]))); return s
    def tris(s): return sum(len(v) for l in s.b.values() for v, _ in l)
    def draw(s, path, eye, at, fov=62, size=(540, 1080), aa=2, fog=1.0, bg=None):
        ms, pl = [], []
        for (key, cut, tint), l in s.b.items(): m = Piece(); V = np.concatenate([v for v, _ in l]); m.V = V.reshape(-1, 3); m.tri = np.arange(len(m.V)).reshape(-1, 3); m.at = np.concatenate([a for _, a in l]).astype(np.float32); m.rgba = s.pics[key]; m.cut = cut; ms.append(m); pl.append((len(ms) - 1, 0, 0, 0, False, tint))
        v = View(eye, at, fov, size); o, d = shoot(ms, v, aa, None, None, pl); c = o[..., :3]; f = s.look.d['fog']; w, h = size; fc = np.array([int(f['color'][i:i + 2], 16) / 255 for i in (1, 3, 5)])
        if bg is None: yy, xx = np.mgrid[0:h, 0:w]; q = v.rays(xx.ravel() + .5, yy.ravel() + .5); bgp = tone(s.look.sky(np.column_stack([q[:, :2], np.maximum(q[:, 2], 0)])), s.look.exposure).reshape(h, w, 3); e = np.degrees(np.arcsin(q[:, 2])).reshape(h, w, 1); bgp = bgp + (fc - bgp) * np.exp(-np.maximum(e, 0) / 6)
        else: bgp = np.tile(np.array([int(bg[i:i + 2], 16) / 255 for i in (1, 3, 5)]), (h, w, 1))
        if fog: k = np.minimum(f['max'], 1 - np.exp(-d * f['density'] * fog))[..., None]; c = c * (1 - k) + fc * k
        c = c * o[..., 3:] + bgp * (1 - o[..., 3:]); Image.fromarray((np.clip(c, 0, 1) * 255).astype(np.uint8)).save(path); print('picture', path, s.tris(), 'triangles', flush=True); return s


SL = -.16                                                                       # the trail falls 16 cm per metre
smooth = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))


def tea_hill(S, x0=-9, x1=75, rows=13, pitch=1.62, near=20, eye=-8.8, seed=1, base=3.1, rise=.62, right=True, r=None):
    """Terraces with rows of tea on both sides of the trail."""
    r = r or np.random.default_rng(seed)
    def h(x, y): x, y = np.asarray(x, float), np.asarray(y, float); up = np.maximum(y - base + .9, 0); dn = np.maximum(-y - base + .6, 0); wob = .35 * np.sin(x * .09 + y * .12) + .22 * np.sin(x * .21 - y * .3 + 1); return SL * x + up * rise + .10 * wob * np.minimum(up + dn, 3) - dn * .50 * (1 if right else 0)
    S.ground(h, x0 - 6, x1 + 30, -26, 34, .75, 'teasoil', '#4a4a26')
    for side in ((1, -1) if right else (1,)):
        for j in range(rows if side > 0 else 9):
            y = side * (base + .55 + pitch * j); sh = r.uniform(0, 3)
            for i in range(int((x1 - x0) / 3)):
                x = x0 + sh + 3 * i; z0, z1 = h(x - 1.5, y), h(x + 1.5, y); d = math.hypot(x - eye, y); n = r.choice(['tea_row_a', 'tea_row_b']); fl = r.random() < .5
                S.put(n if d < near else n + '_far', x, y, float((z0 + z1) / 2), flip=fl, k=1.0) if abs(z1 - z0) < .9 else None
    return h


def trail(S, h, x0=-14, x1=110, w=1.5): S.ground(lambda x, y: SL * x + .02 + .10 * np.abs(y / w) ** 3 * .5, x0, x1, -w, w, .5, 'mud', '#6b5638', 3.0)


def main(folder, which):
    os.makedirs(folder, exist_ok=True); S = Stage(); p = lambda n: os.path.join(folder, n + '.png'); r = np.random.default_rng(4); have = lambda *n: all(k in S.M for k in n); E, A = (-8.8, -.4, 3.3), (6, .3, .3)
    if 'tea' in which:
        S.clear(); h = tea_hill(S); trail(S, h); g = lambda x, y, dz=0: float(h(x, y)) + dz
        S.put('tea_sacks', 4.5, 2.35, g(4.5, 2.35)); S.put('tea_basket', 7.0, 2.2, g(7, 2.2), 40)
        if have('tea_picker_a', 'tea_picker_b'): S.put('tea_picker_a', 9.0, base_y(1) + .2, g(9, base_y(1) + .2)); S.put('tea_picker_b', 14.5, base_y(1), g(14.5, base_y(1))); S.put('tea_picker_a', 18, -base_y(1), g(18, -base_y(1)), 180)
        for x, y in ((24, 22), (38, 25), (52, 21), (33, -17)): S.put('alder' if x % 4 else 'chestnut', x, y, g(x, y), r.uniform(0, 360))
        S.put('rhododendron_a', 27, 13.5, g(27, 13.5)); S.put('pickup_tea', 30, -2.6, g(30, -2.6), 4); S.put('fence_split', -3, -2.2, g(-3, -2.2)); S.put('fence_split', 0, -2.2, g(0, -2.2)); S.draw(p('tea'), E, A, 66, (720, 1280))
    if 'close' in which:
        S.clear(); S.ground(lambda x, y: 0 * x + .0, -14, 20, -8, 12, .5, 'teasoil', '#4a4a26')
        for j in range(5): [S.put(r.choice(['tea_row_a', 'tea_row_b']), -6 + 3 * i + .7 * (j % 2), .8 + 1.62 * j, 0, flip=r.random() < .5) for i in range(7)]
        if have('tea_picker_a'): S.put('tea_picker_a', 1.4, 1.62, 0)
        S.draw(p('tea_close'), (-3.4, -2.9, 2.0), (.6, 1.2, .55), 46, (1100, 760), fog=.5)
    if 'people' in which and have('horon_row'):
        S.clear(); S.ground(lambda x, y: 0 * x, -14, 26, -9, 12, .5, 'square', '#7a7468'); S.put('horon_row', 1.2, 2.2); S.put('kemence_player', -2.2, 1.4, yaw=20); S.put('stool_table_tea', 5.6, 3.0); S.put('tea_sacks', 6.0, .4); S.put('umbrella_stand', 8.0, 3.2); S.draw(p('people'), (-1.2, -5.4, 1.9), (1.2, 2.2, 1.0), 44, (1200, 760), fog=.5)
        if have('cow', 'sheep', 'sheep_b'): S.clear(); S.ground(lambda x, y: 0 * x, -14, 26, -9, 14, .5, 'meadow', '#5f7a34'); S.put('cow', 0, 2.2); S.put('sheep', -2.4, .9, yaw=10); S.put('sheep_b', 2.3, .7, yaw=-160); S.put('sheep_b', 3.4, 2.6, yaw=20); S.put('milk_churns', -3.0, 3.0); S.put('fern_big', 4.9, .9); S.put('tea_wall', -1.5, 4.6); S.put('tea_wall', 1.5, 4.6); S.put('fence_split', 4.5, 4.4); S.draw(p('animals'), (-2.6, -4.2, 1.9), (.4, 1.8, .7), 46, (1200, 760), fog=.5)
    if 'things' in which:
        S.clear(); S.ground(lambda x, y: 0 * x, -24, 36, -9, 14, .5, 'meadow', '#5f7a34'); x = -10
        for n in ('milk_churns', 'fish_crates', 'corn_rack', 'woodpile_long', 'stool_table_tea', 'umbrella_stand', 'beehive_logs', 'lantern_wood', 'fence_split', 'tea_sack', 'tea_basket'): e = S.M[n][0].extras; w = e.get('w', 1); S.put(n, x + w / 2, 1.5); x += w + .7
        S.draw(p('things'), (x / 2 - 10, -9.5, 3.4), (x / 2 - 5.5, 1.5, .6), 42, (1900, 640), fog=.4); S.clear(); S.ground(lambda x, y: 0 * x, -14, 26, -9, 14, .5, 'mud', '#6b5638'); S.put('pickup_tea', 0, 1.2); S.put('tea_sacks', -3.6, .6); S.put('tea_basket', 3.0, .2); S.draw(p('pickup'), (-3.6, -4.6, 2.1), (-.5, .9, .8), 46, (1200, 760), fog=.4)
    if 'plants' in which:
        S.clear(); S.ground(lambda x, y: 0 * x, -24, 46, -9, 24, .5, 'meadow', '#4f6a2c'); x = -9
        for n in ('rhododendron_a', 'rhododendron_b', 'hazel_bush', 'fern_big', 'butterbur', 'kale_bed', 'corn_patch'): e = S.M[n][0].extras; w = e.get('w', 1); S.put(n, x + w / 2, 2.0); x += w + .5
        S.put('alder', -3, 11); S.put('chestnut', 7, 12); S.draw(p('plants'), (-3.6, -9.5, 3.6), (1.6, 3.0, 2.0), 52, (1900, 800), fog=.6); S.clear(); S.ground(lambda x, y: 0 * x, -24, 46, -9, 24, .5, 'meadow', '#4f6a2c'); x = -7
        for n in ('tea_wall', 'moss_boulder_a', 'moss_boulder_b', 'ivy_rocks', 'wet_rocks'): e = S.M[n][0].extras; w = e.get('w', 1); S.put(n, x + w / 2, 2.0); x += w + .5
        S.draw(p('stones'), (-2.6, -5.6, 2.4), (-.4, 2.0, .6), 48, (1700, 700), fog=.4)


def base_y(j, base=3.1, pitch=1.62): return base + .55 + pitch * j - pitch / 2


if __name__ == '__main__': a = sys.argv[1:]; main(a[0] if a else os.path.join(ROOT, 'tmp', 'harita', 'B2', 'view'), a[1:] or ['tea', 'close', 'people', 'things', 'plants'])
