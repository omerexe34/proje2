"""Second half of tools/probes.mjs: packs the picture of the surroundings of a trail and measures what the shader of the wet ground (src/render/wet.js)
has to know about the other pictures: how light and dark the relief of every surface is, and the colours of the sky ahead of the rider.
    python tools/bake/mirror.py balat [--keep] [--numbers: only measure again, for example after new tiles]"""
import json, os, sys
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); GREY = np.array([.35, .45, .20], np.float32); DRY = {'stonewall', 'render', 'brick', 'ashlar', 'quay', 'earthwall', 'rockface', 'metal', 'planks', 'forestfloor', 'meadow'}


def relief(look):
    """Per surface: [mean, 1 / spread] of its light and dark in the shade (joints are dark there, the tops of the stones light), and the values of the alpha
    channel on edges that face the sun: there it is low, but not as low as in the joints and holes (so only the upper half of the relief is asked)."""
    d = os.path.join(ROOT, 'assets', 'tiles', look); r = {}
    for f in sorted(os.listdir(d)):
        n = f[:-5]
        if not f.endswith('.webp') or n in DRY: continue
        a = np.asarray(Image.open(os.path.join(d, f)).convert('RGBA'), np.float32) / 255; q = (a[..., :3] @ GREY) * a[..., 3]; lo, mid = np.percentile(a[..., 3][q > q.mean()], (4, 45)); r[n] = [round(float(q.mean()), 4), round(float(1 / (1.5 * q.std() + 1e-4)), 2), round(float(min(lo, mid - .025)), 3), round(float(mid - .008), 3)]
    return r


def sky(air):
    """Colours of the distance ahead (one for every two degrees from the horizon up) → [the distance itself, the light rim of the sky above it, high sky], sine of the height where the sky begins."""
    a = np.array(air, np.float32).reshape(-1, 3); d = np.linalg.norm(np.diff(a[:9], axis=0), axis=1); k = int(d.argmax()) + 1; k = k if d.max() > 9 else 1; q = [a[:max(1, k)].mean(0), a[k:k + 3].mean(0), a[21:28].mean(0)]
    return ['#%02x%02x%02x' % tuple(int(round(v)) for v in c) for c in q], round(float(np.sin(np.radians(2 * k))), 3)


def ground(a, m):
    """Below the feet of the houses there is nothing: their lowest pixel goes on down to the end of the row, so no sky shines through."""
    y = 0
    for h in (m['rh'][0],) * m['rows'] + (m['rh'][1],) * m['rows']:
        r = a[y:y + h]; o = r[..., 3] > 128; low = h - 1 - o[::-1].argmax(0); f = o.any(0) & (low > h * .45); Y = np.arange(h)[:, None]; fill = f[None] & (Y > low[None]); r[fill] = r[np.where(f, low, 0), np.arange(r.shape[1])][None].repeat(h, 0)[fill]; y += h
    return a


GLOW, KEEP, NIGHT = 32, .875, {'istanbul': 4.}      # height of a row with light columns (pixels), what the houses keep of the height, how much brighter than white lamps are


def pack(a, m):
    """The four rows of houses (two left, two right) somewhat lower, and below them four rows with nothing but light: for damp, rough stones, which smear every
    lamp and every front into one long column. They only differ along the street; colours × alpha like above, divided by the square root of k."""
    k, y, out, light = NIGHT.get(m['look'], 0), 0, [], []; rh = [int(round(h * KEEP)) for h in m['rh']]
    for i in range(2 * m['rows']):
        s = i // m['rows']; h = m['rh'][s]; r = a[y:y + h].astype(np.float32) / 255; y += h; q = (np.arange(h) + .5 - m['pad']) / (h - 2 * m['pad']); up = m['y'][1] + (m['y'][0] - m['y'][1]) * q; w = np.exp(-((up - 2.6) / 3.2) ** 2) * (up > .1); w /= w.sum()
        out.append(np.asarray(Image.fromarray(a[y - h:y], 'RGBa').resize((a.shape[1], rh[s]), Image.BOX if rh[s] == h else Image.LANCZOS)))
        top = r[..., :3].max(-1, keepdims=True); c = np.concatenate([(r[..., :3] * (1 + k * top ** 4)) ** 2, r[..., 3:]], -1); L = np.tensordot(w, c, (0, 0)); grey = L[:, :3].mean(1, keepdims=True); L[:, :3] = np.maximum(grey + (L[:, :3] - grey) * (1.7 if k else 1.2), 0); g = np.exp(-np.linspace(-2, 2, 9) ** 2); g /= g.sum(); L = np.stack([np.convolve(np.pad(L[:, n], 4, 'edge'), g, 'valid') for n in range(4)], -1); light.append(L)
    top = max(1., float(np.percentile(np.stack(light)[..., :3], 99.8))); rows = [np.concatenate([np.sqrt(np.clip(L[:, :3] / top, 0, 1)), np.clip(L[:, 3:], 0, 1)], -1)[None].repeat(GLOW, 0) for L in light]
    out += [np.round(r * 255).astype(np.uint8) for r in rows]; b = np.concatenate(out); full = np.zeros_like(a); full[:b.shape[0]] = b[:a.shape[0]]; n = m['rows'] * sum(rh)
    return full, {'rh': rh, 'py': [round(m['pad'] * n1 / n0, 3) for n0, n1 in zip(m['rh'], rh)], 'glow': [n + GLOW / 2, GLOW], 'k': round(top ** .5, 3)}


def main():
    name = sys.argv[1]; out = os.path.join(ROOT, 'assets', 'levels', name); j = os.path.join(out, 'wet.json'); old = json.load(open(j)) if os.path.exists(j) else {}
    if '--numbers' not in sys.argv:
        m = json.load(open(os.path.join(ROOT, 'tmp', f'mirror_{name}.json'))); a = np.fromfile(os.path.join(ROOT, 'tmp', f'mirror_{name}.raw'), np.uint8).reshape(m['h'], m['w'], 4); old['mirror'] = {k: m[k] for k in ('x0', 'len', 'z', 'y', 'rows', 'pad')}; old['look'] = m['look']; old['sky'], old['rim'] = sky(m['air']); a, more = pack(ground(a.copy(), m), m); old['mirror'].update(more)
        p = os.path.join(out, 'mirror.webp'); q = 78
        while q > 40: Image.fromarray(a, 'RGBA').save(p, 'WEBP', quality=q, alpha_quality=50, method=6, exact=True); q -= 4; n = os.path.getsize(p) // 1024; print(p, n, 'KB'); q = q if n > 640 else 0
        if '--keep' in sys.argv: Image.fromarray(a, 'RGBA').save(os.path.join(ROOT, 'tmp', f'mirror_{name}.png'))
    look = old.get('look', {'galata': 'istanbul'}.get(name, name)); old.update(look=look, relief=relief(look)); json.dump(old, open(j, 'w'), separators=(',', ':')); print(j, old.get('sky'), old.get('rim'), old['relief'])


if __name__ == '__main__': main()
