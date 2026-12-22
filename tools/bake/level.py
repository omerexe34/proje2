"""Light of a whole map on its street: sun with soft shadows of houses, lamps and trees, sky, light thrown back by coloured walls, dirt.
Input: tmp/level_<id>.json/.bin from tools/level.mjs. Output: assets/levels/<id>/strip.webp and light.json.

    python tools/bake/level.py balat [--draft] [--show picture.png]
The game shows   tile × strip × 2   (tile: surface in full sun, see tiles.py), so 128 means "as in the open"; alpha = share of the sun that
arrives (the shadow of the rider only darkens what is in the sun)."""
import json, math, os, sys, time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look import ROOT, Look, tone, untone  # noqa: E402
from tiles import WALLS  # noqa: E402
from trace import Scene, light  # noqa: E402
import noise  # noqa: E402,F401

W, H = 2048, 4096


def load(name):
    d = json.load(open(os.path.join(ROOT, 'tmp', f'level_{name}.json'))); b = np.fromfile(os.path.join(ROOT, 'tmp', f'level_{name}.bin'), np.uint8); get = lambda r, t, k: b[r[0]:r[0] + r[1] * np.dtype(t).itemsize].view(t).reshape(-1, *k); return d, get


def build(d, V): return np.stack([V[..., 0], -V[..., 2], V[..., 1]], -1)          # game axes → builder axes (x right, y into the picture, z up)


def shade_of(look):                                                            # the same as Look.shade() in src/render/look.js
    a = (look.mid * .5 + look.hor * .3 + look.zen * .2) * look.power; e = max(.15, look.dir[2]) / math.pi; return a * .72 + look.sun * e * (.12 * look.wall + .10 * look.street)


def tile_info(look, name, tint):
    """Average albedo of a surface and the light its picture was made with."""
    im = np.asarray(Image.open(os.path.join(ROOT, 'assets', 'tiles', look.name, name + '.webp')).convert('RGB').resize((64, 64)), np.float32).reshape(-1, 3).mean(0) / 255; wall = name in WALLS; L = look.dir; n = np.array((0, -1.0, 0) if wall else (0, 0, 1.0)); amb = (look.zen * .30 + look.mid * .45 + look.hor * .25) * look.power * (.62 if wall else .86) * .92
    if look.lamps: s = look.lamps[1] * (.16 if wall else .20) * (.70 if wall else .84)
    else: s = look.sun * max(0.0, float(n @ L))
    full = s / math.pi + amb; alb = np.clip(untone(im, look.exposure) / full, .01, .9) * np.asarray(tint, np.float32); return alb.astype(np.float32), im * np.asarray(tint, np.float32), full


def main():
    a = sys.argv[1:]; name = a[0]; draft = '--draft' in a; t0 = time.time(); d, get = load(name); look = Look(d['look'])
    # ------------------------------------------------------------------ the scene: street and everything that stands on it
    TV, TA, TE, TS = [], [], [], []; tiles = {}; quads = []
    for m in d['street']:
        P, S, I = get(m['P'], np.float32, (3,)), get(m['S'], np.float32, (2,)), get(m['I'], np.uint32, (3,)); key = (m['tile'], tuple(m['tint']))
        if key not in tiles: tiles[key] = (len(tiles), *tile_info(look, m['tile'], m['tint']))
        k, alb, _, _ = tiles[key]; V = build(d, P)[I]; TV.append(V); TA.append(np.tile(alb, (len(V), 1))); TE.append(np.zeros((len(V), 3), np.float32)); TS.append(np.zeros(len(V), np.float32)); Q = I.reshape(-1, 6); q = Q[:, [0, 1, 2, 5]]; quads.append((np.full(len(q), k), build(d, P)[q], S[q]))
    n_street = sum(len(v) for v in TV); models = []
    for m in d['models']:
        V, R, S, C = [], [], [], []
        for p in m['parts']:
            v = get(p['V'], np.float32, (3, 3)); c = get(p['C'], np.uint8, (4,)).astype(np.float32) / 255; V.append(v); C.append(c[:, :3]); S.append(np.clip(1 - c[:, 3], 0, .8) if p['cut'] else np.zeros(len(v))); R.append(np.zeros(len(v)) if p['cut'] else np.clip((1 - c[:, 3]) * 2, 0, 1))
        models.append([np.concatenate(x) for x in (V, C, S, R)])
    for it in d['items']:
        if it['flat']: continue
        V, C, S, R = models[it['m']]; M = np.array(it['M'], np.float32).reshape(3, 4); v = V @ M[:, :3].T + M[:, 3]; c = C * (1 + (np.array(it['tint'] or (1, 1, 1), np.float32) - 1) * R[:, None]); TV.append(build(d, v)); TA.append(np.zeros((len(v), 3), np.float32)); TE.append(untone(np.clip(c, 0, 1), look.exposure)); TS.append(S.astype(np.float32))
    T = np.concatenate(TV).astype(np.float32); sc = Scene(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3), np.concatenate(TA), np.concatenate(TS)); sc.emi = np.concatenate(TE).astype(np.float32); print(f'{len(T)} triangles ({n_street} street), {time.time() - t0:.0f} s', flush=True)
    if look.lamps:                                                             # night: the lamps that stand on this map
        L = [(np.array(it['M'], np.float32).reshape(3, 4), d['models'][it['m']]['light']) for it in d['items'] if d['models'][it['m']].get('light')]; pos = [M[:, :3] @ np.array(l[:3], np.float32) + M[:, 3] for M, q in L for l in (q if isinstance(q[0], list) else [q])]; look.lamps = (build(d, np.array(pos, np.float32)), look.lamps[1]) if pos else None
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
    amb = soft(amb, .9); ao = soft(ao[..., None], .7); fill = nd.distance_transform_edt(grp < 0, return_distances=False, return_indices=True); amb, ao = amb[fill[0], fill[1]], ao[fill[0], fill[1]]; up = lambda im: np.stack([nd.map_coordinates(im[..., c], [(iy + .5) / g - .5, (ix + .5) / g - .5], order=1, mode='nearest') for c in range(im.shape[2])], 1); amb, ao = up(amb), up(ao)[:, 0]
    # ------------------------------------------------------------------ what the game would show without this file, and what it should show
    kinds = sorted(tiles.values(), key=lambda q: q[0]); alb = np.stack([q[1] for q in kinds])[own[iy, ix]]; pic = np.stack([q[2] for q in kinds])[own[iy, ix]]; cs = np.clip(N @ look.dir.astype(np.float32), 0, 1); sh, e = shade_of(look), look.sun * max(.15, look.dir[2]) / math.pi; uS = tone((sh * .32)[None], look.exposure)[0] / tone(((sh + e) * .32)[None], look.exposure)[0]
    dirt = grime(P, N, ao, d); L = amb + look.sun / math.pi * (cs * sun)[:, None]; want = tone(alb * dirt * L, look.exposure); s = np.clip(sun * np.clip(cs / max(.1, float(look.dir[2])), 0, 1), 0, 1) if False else sun; have = pic * (uS + (1 - uS) * s[:, None]); ratio = np.clip(want / np.maximum(have, .02), 0, 1.99)
    out = np.zeros((h, w, 4), np.float32); out[iy, ix, :3] = ratio * .5; out[iy, ix, 3] = s; f = nd.distance_transform_edt(~use, return_distances=False, return_indices=True); near = nd.binary_dilation(use, iterations=6); out = np.where(near[..., None], out[f[0], f[1]], np.array([.5, .5, .5, 1], np.float32)); od = os.path.join(ROOT, 'assets', 'levels', name); os.makedirs(od, exist_ok=True); im = Image.fromarray((np.clip(out, 0, 1) * 255 + .5).astype(np.uint8), 'RGBA'); p = os.path.join(od, 'strip.webp'); im.save(p, 'WEBP', quality=82, method=4, alpha_quality=70, exact=True)
    # ------------------------------------------------------------------ sun on the rider along the trail
    tops = np.array(d['tops'], np.float32); x = d['x0'] + np.arange(len(tops)) * .25; vis = np.zeros(len(x), np.float32); H2 = (0.5, 0.9, 1.4)
    for hh in H2: q = np.column_stack([x, np.zeros(len(x)), tops + hh]).astype(np.float32); vis += light(sc, look, q, np.tile(look.dir.astype(np.float32), (len(q), 1)), np.tile(look.dir.astype(np.float32), (len(q), 1)), 8, 0, np.full(len(q), .2))[0] / len(H2)
    vis = nd.gaussian_filter1d(vis, 1.0); json.dump(dict(x0=d['x0'], dx=.25, sun=[round(float(v), 2) for v in vis]), open(os.path.join(od, 'light.json'), 'w'), separators=(',', ':')); print(f'{p}: {os.path.getsize(p) // 1024} KB, shade colour {np.round(uS, 2)}, {time.time() - t0:.0f} s', flush=True)
    if '--show' in a: im.convert('RGB').resize((1024, 2048)).save(a[a.index('--show') + 1])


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
