"""New pictures for the roofs of the containers, which the player rides on: pressed steel with depth instead of painted stripes. Nothing is baked: the light on a flat roof is the same everywhere, so the picture is painted
into the place that the roof has in the kit already. Left and right half share it (mirrored), which makes it twice as sharp across the ride: 230 to 260 points per metre instead of 116 to 129. Outline and height stay.
  python tools/bake/box_roof.py assets/models/kit_liman.glb [out=other.glb] [look=folder for pictures]
The ribs are drawn as one sees them riding up from behind, 30° above the roof: behind the near edge the shaded floor, then the far slope, which faces the rider; so they look 2 cm deep without a single triangle."""
import io, os, sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lighter import metres, raw, read, write

CH, HW, CX, PITCH = 2.59, 1.22, .178, .209      # height, half width, corner casting, distance of the ribs
BOXES = {'container_40': 3, 'container_20': 21, 'container_20b': 26, 'container_open': 29, 'container_ramp': 31}
step = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))


def paint(L, w, h, seed, rust=1.0):
    """Picture (h, w, 4) of the roof between the corner castings: along x from -L to L, |y| from 0 (row 0) to HW. Alpha 128: takes the paint of the copy, 255: as it is."""
    k = 2; W, H = w * k, h * k; r = np.random.default_rng(seed); x = np.broadcast_to((np.arange(W) + .5) / W * 2 * L - L, (H, W)).astype(np.float32); y = np.broadcast_to(((np.arange(H) + .5) / H * HW)[:, None], (H, W)).astype(np.float32); px, py = W / (2 * L), H / HW

    def fbm(size, octaves=4, seed=0, gain=.55):      # cloud noise, 0 … 1, size of the largest blots in metres
        q = np.random.default_rng(seed * 77 + 5); o = np.zeros((H, W), np.float32); a = 1; t = 0
        for i in range(octaves): s = size / 2 ** i; n, m = max(2, int(HW / s) + 3), max(2, int(2 * L / s) + 3); g = zoom(q.random((n, m)).astype(np.float32), ((H + 8) / (n - 2), (W + 8) / (m - 2)), order=1, grid_mode=False); o += a * g[4:H + 4, 4:W + 4]; t += a; a *= gain
        return o / t
    big, mid, fine = fbm(.9, 3, seed), fbm(.22, 4, seed + 1), fbm(.03, 3, seed + 2); e0 = L + CX - .42; e0 = round(2 * e0 / PITCH) * PITCH / 2      # ribs between -e0 and e0
    s = (x + e0) % PITCH; end = 1.055; zone = (np.abs(x) < e0) * step(end - y, 0, .012); a0, a1 = .0455, .1635; warp = (mid - .5) * .005; q = s + warp; round_ = .05 * np.sqrt(np.clip(1 - np.clip((end - y) / .05, 0, 1), 0, 1)) ** 2      # rounded ends of the troughs
    in_ = step(q, a0 + round_ * .6, a0 + .004 + round_ * .6) * (1 - step(q, a1 - .003 - round_ * .6, a1 + .001 - round_ * .6)) * zone; d = q - a0; floor = 1 - step(d, .068, .073); near = 1 - step(d, .0, .045)
    c = np.ones((H, W), np.float32); c *= .97 + .10 * (big - .5) + .16 * (mid - .5) + .08 * (fine - .5)
    tro = in_ * floor * (.80 - .26 * near) + in_ * (1 - floor) * (1.02 - .10 * step(d, .100, .118)); c = c * (1 - in_) + tro * (.96 + .16 * (mid - .5)) * in_      # shaded floor, bright far slope
    edge = lambda at, wd: np.exp(-((q - at) / wd) ** 2) * zone; c *= 1 + .13 * edge(a1 + .004, .0035) + .07 * edge(a0 - .005, .004) - .34 * edge(a0 + .003, .0045) * in_ - .20 * edge(a0 + .0705, .003) * in_; c *= 1 - .22 * np.exp(-((y - end) / .010) ** 2) * (np.abs(x) < e0) * (np.abs(q - (a0 + a1) / 2) < .055)
    # ends without ribs, the weld to the frame, the rail along the side, plates that protect the corners
    c *= 1 - .45 * np.exp(-((y - 1.160) / .0045) ** 2) + .10 * np.exp(-((y - 1.170) / .005) ** 2); c *= 1 - .42 * np.exp(-((np.abs(x) - (L - .006)) / .005) ** 2)
    bx, by = np.abs(x) - (L - .21), .84 - y; b = np.maximum(-bx, by); c *= 1 - .30 * np.exp(-(b / .005) ** 2) + .09 * np.exp(-((b + .010) / .005) ** 2)
    # sheets of five ribs, welded: a dark line beside a bright one
    n = np.round((x + e0) / (5 * PITCH)); v = (x + e0) - n * 5 * PITCH + (mid - .5) * .004; seam = (n > 0) * (n < round(2 * e0 / (5 * PITCH)) + 1) * (np.abs(x) < e0 - .02) * (y < 1.16); c *= 1 - .34 * np.exp(-(v / .0042) ** 2) * seam + .12 * np.exp(-((v - .009) / .004) ** 2) * seam
    own = np.zeros((H, W), np.float32); rgb = np.repeat(c[..., None], 3, 2) * np.array([227, 229, 230], np.float32) / 255 * .985
    def lay(col, m): nonlocal rgb, own; m = np.clip(m, 0, 1); rgb = rgb * (1 - m[..., None]) + np.array(col, np.float32) * m[..., None] * (.55 + .5 * np.clip(c, .4, 1.1))[..., None]; own = own * (1 - m) + m
    flat = 1 - in_
    # dust and old water in the troughs, thicker towards the sides where it runs off
    lay((.44, .41, .37), in_ * floor * (.10 + .30 * step(mid, .42, .70) + .22 * step(y, .55, 1.05)) * .85); c2 = step(fbm(.55, 4, seed + 9), .54, .72); rgb *= (1 - .08 * c2 * (1 - own))[..., None]
    # worn by boots, hooks and tyres: thin bright scratches and dark rubber on the flats only, for in the troughs nothing touches
    sc = np.zeros((H, W), np.float32); m = int(L * 16)
    for i in range(m):
        cx, cy, l, a, wd = r.uniform(-L, L), r.uniform(0.03, 1.12), r.uniform(.06, .7) ** 1.3, r.normal(0, .10 if i % 4 else .6), r.uniform(.0012, .0032); u, t = (x - cx) * np.cos(a) + (y - cy) * np.sin(a), -(x - cx) * np.sin(a) + (y - cy) * np.cos(a); np.maximum(sc, np.exp(-(t / wd) ** 2) * (np.abs(u) < l / 2) * r.uniform(.35, 1), out=sc)
    sc *= flat * step(fbm(.05, 3, seed + 12), .38, .56); lay((.80, .80, .78), sc * .55)
    ty = np.zeros((H, W), np.float32)
    for i, cy in enumerate((.10, .23, .37, .55)): t = y - cy - .06 * (fbm(1.6, 2, seed + 20 + i)[0:1] - .5); kn = .55 + .45 * (np.abs((x / .034 + .5 * (t > 0)) % 1 - .5) < .34); np.maximum(ty, np.exp(-(t / .021) ** 4) * kn * step(fbm(1.1, 2, seed + 30 + i)[0:1], .46, .60) * (.9 - .13 * i), out=ty)
    rgb *= (1 - .36 * ty * (flat + .22 * in_))[..., None]
    # rust: chips along the edges of the ribs and the welds, a few places where the paint has come off, each with a brown halo (little in the middle, where the mirrored halves meet)
    ed = np.maximum(np.maximum(edge(a1 + .003, .010), edge(a0 - .003, .010)), .8 * np.exp(-(v / .02) ** 2) * seam); ed = np.maximum(ed, .8 * np.exp(-((y - 1.165) / .02) ** 2)); f = .62 * fbm(.07, 4, seed + 3, .70) + .20 * fbm(.5, 3, seed + 4) + .18 * fine + .075 * ed - .10 * (1 - step(y, .05, .24)); hi = np.quantile(f, 1 - .018 * rust); chip = step(f, hi, hi + .010); halo = step(f, hi - .040, hi + .004) * .34
    lay((.50, .30, .17), halo); lay((.36, .17, .09), chip * (.80 + .4 * (fine - .5))); lay((.60, .31, .13), chip * step(fbm(.018, 2, seed + 6), .60, .78) * .7); rgb *= (1 - .25 * np.clip(gaussian_filter(chip, 1.2) - chip, 0, 1) * 2)[..., None]
    out = np.concatenate([np.clip(rgb, 0, 1) * 255, 128 + 127 * np.clip(own, 0, 1)[..., None]], 2).reshape(h, k, w, k, 4).mean((1, 3)); return np.round(out).astype(np.uint8)


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); path = next(a for a in sys.argv[1:] if '=' not in a); J, D = read(path); D = bytearray(D); new = {}; pics = {}

    def grow(b, stride=None):
        while len(D) % 4: D.append(0)
        J['bufferViews'].append(dict(buffer=0, byteOffset=len(D), byteLength=len(b), **({'byteStride': stride} if stride else {}))); D.extend(b); return len(J['bufferViews']) - 1
    for i in J['scenes'][0]['nodes']:
        d = J['nodes'][i]
        if d['name'] not in BOXES: continue
        p, = J['meshes'][d['mesh']]['primitives']; m = J['materials'][p['material']]; s = J['textures'][m['pbrMetallicRoughness']['baseColorTexture']['index']]['extensions']['EXT_texture_webp']['source']
        if s not in pics: v = J['bufferViews'][J['images'][s]['bufferView']]; q = v.get('byteOffset', 0); pics[s] = np.asarray(Image.open(io.BytesIO(bytes(D[q:q + v['byteLength']]))).convert('RGBA')).copy()
        im = pics[s]; HH, WW = im.shape[:2]; V, I = metres(J, D, d, p), raw(J, D, p['indices']).reshape(-1, 3).astype(np.int64); uv = raw(J, D, p['attributes']['TEXCOORD_0']) / 65535. * [WW, HH]; T = V[I]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); a = np.linalg.norm(n, axis=1) / 2; top = (n[:, 2] / (2 * a + 1e-12) > .99) & (np.abs(T[:, :, 2] - CH).max(1) < .004)
        t = np.nonzero(top & (a > 5))[0]; e = np.unique(I[t]); xs = (V[e][:, 0].min(), V[e][:, 0].max()); c, L = sum(xs) / 2, (xs[1] - xs[0]) / 2; F = np.linalg.lstsq(np.c_[V[e][:, 0], V[e][:, 1], np.ones(len(e))], uv[e], rcond=None)[0]; assert abs(F[0, 1]) + abs(F[1, 0]) < .5 and F[0, 0] > 0 and F[1, 1] > 0, (d['name'], F)
        gone = top & (T[:, :, 0].min(1) > xs[0] - .004) & (T[:, :, 0].max(1) < xs[1] + .004); area = a[gone].sum(); assert abs(area - 4 * L * HW) < .02, (d['name'], area, 4 * L * HW); at = lambda x, y: np.array([x, y, 1.0]) @ F; (u0, v0), (u1, v1) = at(xs[0], -HW), at(xs[1], HW)
        X0, Y0, X1, Y1 = int(np.floor(u0)) - 1, int(np.floor(v0)) - 1, int(np.ceil(u1)) + 1, int(np.ceil(v1)) + 1; X0, Y0 = max(X0, 0), max(Y0, 0); w, h = round(u1 - u0), round(v1 - v0); P = paint(L, w, h, BOXES[d['name']], 1.35 if d['name'] == 'container_20b' else 1.0); ix = np.clip(np.arange(X0, X1) - round(u0), 0, w - 1); iy = np.clip(np.arange(Y0, Y1) - round(v0), 0, h - 1); im[Y0:Y1, X0:X1] = P[iy][:, ix]
        if o.get('look'): Image.fromarray(P[..., :3]).save(os.path.join(o['look'], d['name'] + '.png'))
        # two halves instead of the old sheet: six points of their own, the picture mirrored about the middle of the roof
        S, C = np.array(d.get('scale', (1, 1, 1))), np.array(d.get('translation', (0, 0, 0))); Q = np.array([(x, y, CH) for y in (-HW, 0, HW) for x in xs]); UV = np.array([(u, v0 + (v1 - v0) * abs(y) / HW) for y in (-HW, 0, HW) for u in (u0, u1)]); f = []
        for k, j in p['attributes'].items():
            A = J['accessors'][j]; R = raw(J, D, j); E = np.round((np.stack([Q[:, 0], Q[:, 2], -Q[:, 1]], 1) - C) / S * 32767) if k == 'POSITION' else np.round(UV / [WW, HH] * 65535); assert k in ('POSITION', 'TEXCOORD_0') and A['componentType'] in ((5122,) if k == 'POSITION' else (5123,)); R = np.concatenate([R, E.astype(R.dtype)]); w_ = R.dtype.itemsize * R.shape[1]; st = (w_ + 3) // 4 * 4; b = np.zeros((len(R), st), 'u1'); b[:, :w_] = np.frombuffer(R.tobytes(), 'u1').reshape(len(R), w_)
            J['accessors'].append({**A, 'bufferView': grow(b.tobytes(), st), 'byteOffset': 0, 'count': len(R)}); J['bufferViews'][-1]['target'] = 34962; p['attributes'][k] = len(J['accessors']) - 1
        z = len(V); f = np.array([[z, z + 1, z + 3], [z, z + 3, z + 2], [z + 2, z + 3, z + 5], [z + 2, z + 5, z + 4]]); g = I[~gone]; bars = d.get('extras', {}).get('bars', 0); new[id(p)] = np.concatenate([g[:len(g) - bars], f, g[len(g) - bars:]]); print(f"{d['name']}: roof {2 * L:.2f} m, {w} × {h} points, {w / 2 / L:.0f} along and {h / HW:.0f} across per metre, {len(I)} → {len(new[id(p)])} triangles")
    for s, im in pics.items(): b = io.BytesIO(); Image.fromarray(im).save(b, 'WEBP', quality=int(o.get('quality', 88)), alpha_quality=90, method=6, exact=True); J['images'][s] = {**J['images'][s], 'bufferView': grow(b.getvalue())}
    write(J, bytes(D), new, o.get('out', path))


if __name__ == '__main__': main()
