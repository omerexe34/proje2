"""Light on the outermost 0.3 m of a trail that has a hillside beside it, read back from the finished strip and added to light.json as
`edge`: { x0, dx, l: …, r: … } (left and right border; for every place four bytes, sun, red, green, blue as they are in the strip, base64). hill.js continues it on the slope, so that
neither the shadow of a tree nor the colour of the light stops at the border of the trail.
    python tools/bake/edge.py uludag           level.py calls it after every bake; needs tmp/level_<id>.json/.bin (tools/level.mjs <id> keep=1)"""
import base64, json, os, sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HILL = {'uludag': (-4.62, 2.12), 'sarialan': (-4.62, 2.12), 'kapadokya': (-4.62, 2.12), 'karadeniz': (-4.62, 2.12)}                     # borders of the trail (z)


def edge(name, dx=.25):
    if name not in HILL: return
    d = json.load(open(os.path.join(ROOT, 'tmp', f'level_{name}.json'))); b = np.fromfile(os.path.join(ROOT, 'tmp', f'level_{name}.bin'), np.uint8); get = lambda r, t, k: b[r[0]:r[0] + r[1] * np.dtype(t).itemsize].view(t).reshape(-1, *k)
    od = os.path.join(ROOT, 'assets', 'levels', name); im = np.asarray(Image.open(os.path.join(od, 'strip.webp')).convert('RGBA'), np.float32) / 255; H, W = im.shape[:2]; P, S = [], []
    for m in d['street']: I = get(m['I'], np.uint32, (3,)).reshape(-1, 6)[:, [0, 1, 2, 5]]; P.append(get(m['P'], np.float32, (3,))[I]); S.append(get(m['S'], np.float32, (2,))[I])
    P, S = np.concatenate(P), np.concatenate(S); f = (np.ptp(P[..., 2], 1) > .2) & (np.ptp(P[..., 0], 1) > .02); P, S = P[f], S[f]          # corners: front left, front right, back right, back left
    x0 = d['x0']; n = int((P[..., 0].max() - x0) / dx); out = dict(x0=x0, dx=dx)
    for key, z in zip('lr', HILL[name]):
        A, w = np.zeros((n, 4)), np.zeros(n)
        for i in np.nonzero(np.abs(P[..., 2] - z).min(1) < .01)[0]:
            xa, xb = P[i, 0, 0], P[i, 1, 0]; k = max(1, int((xb - xa) / .06)); s = (np.arange(k) + .5) / k; px = (S[i, 0, 0] * (1 - s) + S[i, 1, 0] * s) * W; v = (z - np.sign(z) * np.arange(.05, .34, .07) - P[i, 0, 2]) / (P[i, 3, 2] - P[i, 0, 2]); y = (1 - (S[i, 0, 1] * (1 - v) + S[i, 3, 1] * v)) * H
            c = im[np.clip(y, 0, H - 1).astype(int)[:, None], np.clip(px, 0, W - 1).astype(int)].mean(0); j = np.clip(np.round((xa + (xb - xa) * s - x0) / dx).astype(int), 0, n - 1); np.add.at(A, j, c[:, [3, 0, 1, 2]]); np.add.at(w, j, 1)
        ok = np.nonzero(w)[0]; A = np.stack([np.interp(np.arange(n), ok, A[ok, c] / w[ok]) for c in range(4)], 1); out[key] = base64.b64encode(np.clip(np.round(A * 255), 0, 255).astype(np.uint8).tobytes()).decode()
    p = os.path.join(od, 'light.json'); j = json.load(open(p)); j['edge'] = out; json.dump(j, open(p, 'w'), separators=(',', ':')); print(f'{name}: border light, {n} places, light.json {os.path.getsize(p) // 1024} KB', flush=True)


if __name__ == '__main__': [edge(n) for n in sys.argv[1:] or HILL]
