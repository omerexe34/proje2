"""Light of a whole map on its street: sun with soft shadows of houses, lamps and trees, sky, light thrown back by coloured walls, dirt.
Input: tmp/level_<id>.json/.bin from tools/level.mjs. Output: assets/levels/<id>/strip.webp and light.json.

    python tools/bake/level.py balat [--draft] [--show picture.png] [--out folder]
The game shows   tile × strip × 2   (tile: surface in full sun, see tiles.py), so 128 means "as in the open"; alpha = share of the sun that
arrives (the shadow of the rider only darkens what is in the sun).
Night maps (looks with `lamps`): the tiles were lit by lamps already, so alpha is 1 everywhere and the strip alone makes pools and dark gaps.
`wet` in looks.json: rain on the street, which mirrors lamps, windows and neon signs towards a rider who comes down the street."""
import json, math, os, re, sys, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look import ROOT, Look, lin, tone, untone  # noqa: E402
from tiles import WALLS  # noqa: E402
from trace import Scene, light, reflect  # noqa: E402
import noise  # noqa: E402,F401

W, H = 2048, 4096
GLOW, BULB, TOP = 40.0, 3.0, 16.0                                                    # light of what kits list in `glow`, per radius^1.5: coloured tubes, warm bulbs; most that one group gives


def load(name):
    d = json.load(open(os.path.join(ROOT, 'tmp', f'level_{name}.json'))); b = np.fromfile(os.path.join(ROOT, 'tmp', f'level_{name}.bin'), np.uint8); get = lambda r, t, k: b[r[0]:r[0] + r[1] * np.dtype(t).itemsize].view(t).reshape(-1, *k); return d, get


def build(d, V): return np.stack([V[..., 0], -V[..., 2], V[..., 1]], -1)          # game axes → builder axes (x right, y into the picture, z up)


class Gaps:
    """Sun between the leaves of trees. A leaf card has one even transparency, and four of them one behind the other are a black slab. Here the sun finds gaps: they lie in groups,
    many where the crown is thin (its edge gets ragged), few in the middle, and the disc of the sun makes their light on the ground round and soft, the softer the higher the leaves are.
    looks.json:  "gaps": { "of": names of the trees, "share": open part of a dense crown, "size": metres of one gap }"""
    N, WIDE = 2048, 24.0                                                       # the pattern repeats after 24 m, across the sun's rays
    def __init__(s, sc, look, leaf, of, share=.16, size=.11, dim=.30, sharp=1.0):
        from scipy import ndimage as nd
        L = look.dir / np.linalg.norm(look.dir); a = np.cross((0, 0, 1.0), L); a /= np.linalg.norm(a); s.sc, s.leaf, s.share, s.dim, s.sharp, s.A, s.B = sc, leaf, share, dim, sharp, a.astype(np.float32), np.cross(L, a).astype(np.float32); s.bare = Scene(sc.T[~leaf].reshape(-1, 3), np.arange(3 * (~leaf).sum()).reshape(-1, 3), sc.alb[~leaf], sc.soft[~leaf])
        r = np.random.default_rng(31); k = s.N / s.WIDE
        def cloud(*q):                                                         # sum of blurred noise, then every value replaced by its rank: evenly spread over 0…1, so `cloud < p` is open on exactly the part p
            o = 0
            for m, w in q: g = nd.gaussian_filter(r.standard_normal((s.N, s.N)).astype(np.float32), m * k, mode='wrap'); o = o + g / g.std() * w
            e = np.empty(s.N * s.N, np.float32); e[np.argsort(o.ravel(), kind='stable')] = np.linspace(0, 1, s.N * s.N, dtype=np.float32); return e.reshape(s.N, s.N)
        s.fine, s.group = cloud((size, 1), (size * .45, .55)), cloud((size * 9, 1), (size * 4, .7))

    def __call__(s, o, d, mean=False):
        """Share of the sun that arrives; mean: without the single spots (for the rider, whose light would flicker)."""
        o, d = o.astype(np.float32), d.astype(np.float32); out = np.ones(len(o), np.float32); idx = np.arange(len(o)); met = np.full(len(o), -1, np.float32); go_on = np.zeros(len(o), np.float32); O, D = o, d
        for _ in range(4):
            t = s.sc.sc.run(O, D, output=1); p = t['primID']; h = np.nonzero(p >= 0)[0]; go_on[idx[h]] += t['tfar'][h]; out[idx[h]] *= s.sc.soft[p[h]]; q = h[s.leaf[p[h]] & (met[idx[h]] < 0)]; met[idx[q]] = go_on[idx[q]]; g = h[s.sc.soft[p[h]] > 0]
            if not len(g): break
            O = O[g] + D[g] * (t['tfar'][g][:, None] + .004); D = D[g]; idx = idx[g]
        i = np.nonzero(met >= 0)[0]
        if not len(i): return out
        from scipy import ndimage as nd
        w = met[i] * s.sharp; at = lambda pic, k=s.N / s.WIDE: nd.map_coordinates(pic, [((o[i] @ s.B) + w * (d[i] @ s.B)) * k, ((o[i] @ s.A) + w * (d[i] @ s.A)) * k], order=1, mode='grid-wrap'); part = 1 - (1 - np.clip(s.share * 2.2 * at(s.group) ** 1.2, 0, .9)) * (1 - out[i]) ** 1.1; gap = part if mean else (at(s.fine) < part).astype(np.float32)
        e = np.nonzero(gap > 0)[0]; free = np.zeros(len(i), np.float32); free[e] = s.bare.shade(o[i[e]], d[i[e]]); out[i] = gap * free + (1 - gap) * s.dim * out[i]; return out


def shade_of(look):                                                            # the same as Look.shade() in src/render/look.js
    a = (look.mid * .5 + look.hor * .3 + look.zen * .2) * look.power; e = max(.15, look.dir[2]) / math.pi; return a * .72 + look.sun * e * (.12 * look.wall + .10 * look.street)


def tile_info(look, name, tint):
    """Average albedo of a surface and the light its picture was made with."""
    im = np.asarray(Image.open(os.path.join(ROOT, 'assets', 'tiles', look.name, name + '.webp')).convert('RGB').resize((64, 64)), np.float32).reshape(-1, 3).mean(0) / 255; wall = name in WALLS; L = look.dir; n = np.array((0, -1.0, 0) if wall else (0, 0, 1.0)); amb = (look.zen * .30 + look.mid * .45 + look.hor * .25) * look.power * (.62 if wall else .86) * .92
    if look.lamps: s = look.lamps[1] * (.16 if wall else .20) * (.70 if wall else .84)
    else: s = look.sun * max(0.0, float(n @ L))
    full = s / math.pi + amb; wet = look.d.get('wet', {})
    if name in wet.get('tiles', ()): return (im / im.mean() * wet.get('albedo', .11) * np.asarray(tint, np.float32)).astype(np.float32), im * np.asarray(tint, np.float32), full      # wet stone: its picture has no light in it (floors.rainlight)
    alb = np.clip(untone(im, look.exposure) / full, .01, .9) * np.asarray(tint, np.float32); return alb.astype(np.float32), im * np.asarray(tint, np.float32), full


def main():
    a = sys.argv[1:]; name = a[0]; draft = '--draft' in a; t0 = time.time(); d, get = load(name); look = Look(d['look']); flat = Look(look.base); look = look.scene()
    # ------------------------------------------------------------------ the scene: street and everything that stands on it
    TV, TA, TE, TS = [], [], [], []; tiles = {}; quads = []
    for m in d['street']:
        P, S, I = get(m['P'], np.float32, (3,)), get(m['S'], np.float32, (2,)), get(m['I'], np.uint32, (3,)); key = (m['tile'], tuple(m['tint']))
        if key not in tiles: tiles[key] = (len(tiles), *tile_info(flat, m['tile'], m['tint']))
        k, alb, _, _ = tiles[key]; V = build(d, P)[I]; TV.append(V); TA.append(np.tile(alb, (len(V), 1))); TE.append(np.zeros((len(V), 3), np.float32)); TS.append(np.zeros(len(V), np.float32)); Q = I.reshape(-1, 6); q = Q[:, [0, 1, 2, 5]]; quads.append((np.full(len(q), k), build(d, P)[q], S[q]))
    n_street = sum(len(v) for v in TV); models = []; gaps = None if look.lamps else look.d.get('gaps'); TL = [np.zeros(n_street, bool)]
    LOW = re.compile('grass|flowers|fern')                                     # blades let light through: a soft shade instead of black shapes on the border of the trail
    for m in d['models']:
        V, R, S, C, K = [], [], [], [], []
        for p in m['parts']:
            v = get(p['V'], np.float32, (3, 3)); c = get(p['C'], np.uint8, (4,)).astype(np.float32) / 255; V.append(v); C.append(c[:, :3]); S.append(1 - (1 - np.clip(1 - c[:, 3], 0, .8)) * (.38 if LOW.match(m['name']) else 1) if p['cut'] else np.zeros(len(v))); R.append(np.zeros(len(v)) if p['cut'] else np.clip((1 - c[:, 3]) * 2, 0, 1)); K.append(np.full(len(v), bool(p['cut'])))
        models.append([np.concatenate(x) for x in (V, C, S, R, K)])
    for it in d['items']:
        if it['flat']: continue
        V, C, S, R, K = models[it['m']]; M = np.array(it['M'], np.float32).reshape(3, 4); v = V @ M[:, :3].T + M[:, 3]; c = C * (1 + (np.array(it['tint'] or (1, 1, 1), np.float32) - 1) * R[:, None]); TV.append(build(d, v)); TA.append(np.zeros((len(v), 3), np.float32)); TE.append(untone(np.clip(c, 0, 1), look.exposure) * (look.d.get('wet', {}).get('neon', 1.0) if d['models'][it['m']]['name'].startswith('neon_') else 1.0)); TS.append(S.astype(np.float32)); TL.append(K if gaps and re.match(gaps['of'], d['models'][it['m']]['name']) else np.zeros(len(v), bool))
    T = np.concatenate(TV).astype(np.float32); sc = Scene(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), np.concatenate(TA), np.concatenate(TS)); sc.emi = np.concatenate(TE).astype(np.float32); sc.sunray = Gaps(sc, look, np.concatenate(TL), **gaps) if gaps else None; print(f'{len(T)} triangles ({n_street} street), {time.time() - t0:.0f} s', flush=True)
    if look.lamps:                                                             # night: the lamps that stand on this map
        L = [(np.array(it['M'], np.float32).reshape(3, 4), d['models'][it['m']]['light']) for it in d['items'] if d['models'][it['m']].get('light')]; pos = [M[:, :3] @ np.array(l[:3], np.float32) + M[:, 3] for M, q in L for l in (q if isinstance(q[0], list) else [q])]; col = [look.lamps[1]] * len(pos)
        G = [(M[:, :3] @ np.array((q[0], q[2], -q[1]), np.float32) + M[:, 3], (k := lin(q[4])) * (GLOW if k.min() < .2 * k.max() else BULB) * min(q[3], 1.2) ** 1.5) for it in d['items'] if not it['flat'] for M in [np.array(it['M'], np.float32).reshape(3, 4)] for q in d['models'][it['m']].get('glow') or ()]; near = {}
        for p, c in G:
            if p[2] > -12: near.setdefault(tuple(np.round(p / 1.6).astype(int)), []).append((p, c))
        for g in near.values(): w = np.array([c.max() for _, c in g]); pos.append((np.array([p for p, _ in g]) * w[:, None]).sum(0) / w.sum()); c = np.sum([c for _, c in g], 0); col.append(c * min(1, TOP / c.max()))          # bulbs of one string count as one lamp
        look.lamps = (build(d, np.array(pos, np.float32)), look.lamps[1]) if pos else None; look.cols = np.array(col, np.float32); print(len(pos), 'lamps', flush=True)
    # ------------------------------------------------------------------ texels of the strip
    k = 2 if draft else 1; w, h = W // k, H // k; own = np.full((h, w), -1, np.int32); PX = np.zeros((h, w, 3), np.float32); NX = np.zeros((h, w, 3), np.float32); K = np.concatenate([q[0] for q in quads]); PQ = np.concatenate([q[1] for q in quads]); SQ = np.concatenate([q[2] for q in quads]); area = np.linalg.norm(np.cross(PQ[:, 1] - PQ[:, 0], PQ[:, 3] - PQ[:, 0]), axis=1)
    for i in np.argsort(area):                                                 # quads are upright rectangles on the strip: corners 0 front left, 1 front right, 2 back right, 3 back left
        x0, x1 = SQ[i, 0, 0] * w, SQ[i, 1, 0] * w; y0, y1 = (1 - SQ[i, 2, 1]) * h, (1 - SQ[i, 0, 1]) * h; X = np.arange(max(0, math.floor(x0)), min(w, math.ceil(x1 + 1e-4))); Y = np.arange(max(0, math.floor(y0)), min(h, math.ceil(y1 + 1e-4)))
        if not len(X) or not len(Y) or x1 - x0 < 1e-3 or y1 - y0 < 1e-3: continue
        u = np.clip((X + .5 - x0) / (x1 - x0), 0, 1)[None, :, None]; v = np.clip((Y + .5 - y0) / (y1 - y0), 0, 1)[:, None, None]; A, B, C, D = PQ[i]; p = (D * (1 - u) + C * u) * (1 - v) + (A * (1 - u) + B * u) * v; n = np.cross(B - A, D - A); n /= np.linalg.norm(n) + 1e-9; s = np.ix_(Y, X); own[s] = K[i]; PX[s] = p; NX[s] = n
    use = own >= 0; print(f'{use.sum() / 1e6:.2f} M texels in use, {time.time() - t0:.0f} s', flush=True)
    # sun at full size, sky and bounce light at a third of it
    iy, ix = np.nonzero(use); P, N = PX[iy, ix], NX[iy, ix]; sun = light(sc, look, P, N, N, 6 if draft else 12, 0, np.full(len(P), .03 * k))[0] if not look.lamps else np.zeros(len(P), np.float32); print(f'sun {time.time() - t0:.0f} s', flush=True)
    g = 3; cy, cx = np.mgrid[g // 2:h:g, g // 2:w:g]; cu = use[cy, cx]; P2, N2 = PX[cy, cx][cu], NX[cy, cx][cu]; r = light(sc, look, P2, N2, N2, 0, 12 if draft else 40, np.full(len(P2), .03), near=.7); amb = np.zeros((*cu.shape, 3), np.float32); amb[cu] = r[1]; ao = np.zeros(cu.shape, np.float32); ao[cu] = r[2]; print(f'sky {time.time() - t0:.0f} s', flush=True)
    from scipy import ndimage as nd
    ow = np.where(cu, own[cy, cx], -1); side = (np.abs(NX[cy, cx][..., 2]) > .5).astype(int); grp = np.where(cu, side, -1)
    def soft(img, s):                                                          # blur inside floors or walls only
        out = np.zeros_like(img)
        for q in (0, 1):
            m = (grp == q).astype(np.float32); den = nd.gaussian_filter(m, s) + 1e-6
            for c in range(img.shape[2]): out[..., c] += np.where(grp == q, nd.gaussian_filter(img[..., c] * m, s) / den, 0)
        return out
    wet = look.d.get('wet'); gl = np.zeros_like(amb)
    if wet: gl[cu] = shine(sc, look, wet, P2, N2, 12 if draft else 48); gl = soft(gl, .8); print(f'wet {time.time() - t0:.0f} s', flush=True)
    amb = soft(amb, .9); ao = soft(ao[..., None], .7); fill = nd.distance_transform_edt(grp < 0, return_distances=False, return_indices=True); amb, ao = amb[fill[0], fill[1]], ao[fill[0], fill[1]]; up = lambda im: np.stack([nd.map_coordinates(im[..., c], [(iy + .5) / g - .5, (ix + .5) / g - .5], order=1, mode='nearest') for c in range(im.shape[2])], 1); gl = up(gl[fill[0], fill[1]]); amb, ao = up(amb), up(ao)[:, 0]
    # ------------------------------------------------------------------ what the game would show without this file, and what it should show
    kinds = sorted(tiles.values(), key=lambda q: q[0]); alb = np.stack([q[1] for q in kinds])[own[iy, ix]]; pic = np.stack([q[2] for q in kinds])[own[iy, ix]]; cs = np.clip(N @ look.dir.astype(np.float32), 0, 1); sh, e = shade_of(look), look.sun * max(.15, look.dir[2]) / math.pi; uS = tone((sh * .32)[None], look.exposure)[0] / tone(((sh + e) * .32)[None], look.exposure)[0]
    dirt = grime(P, N, ao, d); bump = 1.0; extra = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + '_ground.py')
    if os.path.exists(extra):                                                  # ground of a trail with traces of its own (tracks, ruts, rills …): colour and the relief that the low sun shows
        import importlib.util; sp = importlib.util.spec_from_file_location("ground", extra); own_ground = importlib.util.module_from_spec(sp); sp.loader.exec_module(own_ground); more, bump = own_ground.paint(P, N, np.array([q[0] for q in sorted(tiles, key=lambda q: tiles[q][0])])[own[iy, ix]], d, look); dirt = dirt * more; print(f'ground {time.time() - t0:.0f} s', flush=True)
    L = amb + look.sun / math.pi * (cs * sun * bump)[:, None]; want = tone(alb * dirt * L + gl * np.sqrt(dirt), look.exposure); s = np.ones_like(sun) if look.lamps else sun; have = pic * (uS + (1 - uS) * s[:, None]); ratio = want / np.maximum(have, .02)
    over = (ratio > 1.99).mean(0) * 100
    if look.lamps: ratio /= np.maximum(1, ratio.max(1, keepdims=True) / 1.98)   # too bright: keep the hue
    print('clipped R G B %.2f %.2f %.2f %%, light p5 p50 p95 %s' % (*over, np.round(np.percentile(ratio.mean(1), (5, 50, 95)), 2)), flush=True); ratio = np.clip(ratio, 0, 1.99)
    if over.max() > 2: raise SystemExit('more than 2 % of the strip is cut off: the light of this look does not fit its tiles')
    out = np.zeros((h, w, 4), np.float32); out[iy, ix, :3] = ratio * .5; out[iy, ix, 3] = s; f = nd.distance_transform_edt(~use, return_distances=False, return_indices=True); near = nd.binary_dilation(use, iterations=6); out = np.where(near[..., None], out[f[0], f[1]], np.array([.5, .5, .5, 1], np.float32)); od = a[a.index('--out') + 1] if '--out' in a else os.path.join(ROOT, 'assets', 'levels', name); os.makedirs(od, exist_ok=True); im = Image.fromarray((np.clip(out, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA'); p = os.path.join(od, 'strip.webp'); im.save(p, 'WEBP', quality=82, method=4, alpha_quality=70, exact=True)
    # ------------------------------------------------------------------ sun on the rider along the trail
    tops = np.array(d['tops'], np.float32); x = d['x0'] + np.arange(len(tops)) * .25; vis = np.zeros(len(x), np.float32); H2 = (0.5, 0.9, 1.4); sc.sunray = (lambda o, e, f=sc.sunray: f(o, e, True)) if gaps else None
    for hh in H2: q = np.column_stack([x, np.zeros(len(x)), tops + hh]).astype(np.float32); vis += light(sc, look, q, np.tile(look.dir.astype(np.float32), (len(q), 1)), np.tile(look.dir.astype(np.float32), (len(q), 1)), 8, 0, np.full(len(q), .2))[0] / len(H2)
    vis = nd.gaussian_filter1d(vis, 1.0); json.dump(dict(x0=d['x0'], dx=.25, cut=1, sun=[round(float(v), 2) for v in vis]), open(os.path.join(od, 'light.json'), 'w'), separators=(',', ':')); print(f'{p}: {os.path.getsize(p) // 1024} KB, shade colour {np.round(uS, 2)}, {time.time() - t0:.0f} s', flush=True)
    if '--out' not in a: from edge import edge; edge(name)                       # light that the hillside takes over from the trail
    if '--show' in a: im.convert('RGB').resize((1024, 2048)).save(a[a.index('--show') + 1])


def shine(sc, look, wet, P, N, n):
    """Light that wet paving mirrors to a rider who comes down the street (eyes 7–17 m before each point, 4 m up). Damp stones blur it into long
    streaks, puddles in the hollows and along the kerb show it sharp. → radiance (n, 3)"""
    floor = N[:, 2] > .5; o = np.zeros((len(P), 3), np.float32); p, nn = P[floor], N[floor]; x, y = p[:, 0], p[:, 1]; q = _n(x * .21, y * .55, 6) + .35 * _n(x * 1.3, y * 1.9, 7); k = np.clip((q - wet.get('dry', .55)) / .30, 0, 1); k = np.maximum(k * k * (3 - 2 * k), .8 * np.exp(-((y - 4.15) / .30) ** 2) * np.clip(.5 + q, 0, 1)); rough = (.40 - .24 * k).astype(np.float32)
    m = nn + np.column_stack([_n(x * 3.1, y * 3.1, 8), _n(x * 3.1, y * 3.1, 9), np.zeros(len(p))]) * (.020 * (1 - .8 * k))[:, None]; m /= np.linalg.norm(m, axis=1, keepdims=True); m = m.astype(np.float32); off = np.column_stack([x, np.zeros(len(p)), p[:, 2]]).astype(np.float32); E = np.array([(-7, 0, 4.0), (-11, 0, 4.0), (-17, 0, 4.0)], np.float32); g = reflect(sc, look, p, m, nn, E, rough, n, off=off); F = np.zeros(len(p), np.float32); g2 = np.zeros_like(g); pos, col = look.lamps[0], look.cols; a2 = np.maximum(rough, .22) ** 4
    for e in E:                                                                # the lamps themselves: too small for the rays above
        v = off + e - p; v /= np.linalg.norm(v, axis=1, keepdims=True); f = .02 + .98 * (1 - np.clip((v * m).sum(1), 0, 1)) ** 5; F += f / len(E); vz = np.maximum((v * m).sum(1), .15)
        for j in range(len(pos)):
            i = np.nonzero((np.abs(pos[j, 0] - x) < 34) & (pos[j, 0] > x - 3))[0]
            if not len(i): continue
            l = pos[j] - p[i]; D = np.linalg.norm(l, axis=1); l /= D[:, None]; hv = l + v[i]; hv /= np.linalg.norm(hv, axis=1, keepdims=True); c = np.clip((hv * m[i]).sum(1), 0, 1); w = a2[i] / (math.pi * (c * c * (a2[i] - 1) + 1) ** 2) * f[i] / (4 * vz[i] + .5) / (D * D + 1.5) * ((l * nn[i]).sum(1) > 0); b = w > 2e-4; i, l, D, w = i[b], l[b], D[b], w[b]
            if len(i): t = sc.sc.run((p[i] + nn[i] * 2e-3).astype(np.float32), l.astype(np.float32), output=1); w = w * ((t['primID'] < 0) | (t['tfar'] > D - .3)); g2[i] += (w / len(E))[:, None] * col[j]
    o[floor] = (np.minimum(g, 5) * F[:, None] + g2) * wet.get('gain', 1.0) * (.75 + .5 * k)[:, None]; return o


def grime(P, N, ao, d):
    """Wear and dirt over metres: darker in corners and along the kerb, patches, a polished line where everybody rides. Factor (n, 1…3)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; nz = lambda sx, sy, k: noise.fbm2(x * sx + k * 17.3, (y if True else z) * sy + k * 5.1, 3, seed=11 + k) if hasattr(noise, 'fbm2') else _n(x * sx, y * sy, k); floor = np.abs(N[:, 2]) > .5; a = np.where(floor, nz(.23, .5, 1), _n(x * .3, z * .5, 2)); b = np.where(floor, nz(1.1, 1.4, 3), _n(x * 1.3, z * .9, 4)); f = 1 + .10 * a + .07 * b - .42 * np.clip(ao, 0, 1) ** 1.2
    kerb = np.exp(-((y - 4.25) / .22) ** 2) * floor; f *= 1 - .20 * kerb * (.6 + .5 * b); line = np.exp(-(y / .55) ** 2) * floor; f *= 1 + .05 * line - .03 * line * b; return np.clip(f, .35, 1.25)[:, None] * np.array([1.0, .995, .985], np.float32) ** (np.clip(ao, 0, 1)[:, None] * 4)


_G = np.random.default_rng(5).standard_normal((512, 512)).astype(np.float32)
def _n(u, v, k):
    from scipy import ndimage as nd
    o = np.zeros(len(u), np.float32); amp = 1.0
    for j in range(3): o += amp * nd.map_coordinates(_G, [(v * 2 ** j + k * 31.7) % 512, (u * 2 ** j + k * 13.1) % 512], order=1, mode='wrap'); amp *= .5
    return o / 1.2


if __name__ == '__main__': main()
