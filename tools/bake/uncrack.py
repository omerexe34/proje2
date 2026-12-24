"""Takes the big cracks out of a street tile. A tile repeats every four metres, and with it one and the same Y-shaped crack lay on the road again and again, in a straight row to the horizon.
python uncrack.py <tile.webp> <out.webp> [keep=0.0]        keep: how much of the cracks stays (0 none … 1 all)"""
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
src, dst = sys.argv[1:3]; keep = float(next((a[5:] for a in sys.argv[3:] if a.startswith('keep=')), 0))
im = Image.open(src); A = np.asarray(im.convert('RGBA')).astype(np.float32); g = A[..., :3].mean(2)
soft = nd.gaussian_filter(g, 9, mode='wrap'); fine = nd.gaussian_filter(g, 1.0, mode='wrap'); dark = (soft - fine) > 24
join = nd.binary_dilation(np.pad(dark, 64, mode='wrap'), iterations=5); lab, n = nd.label(join); box = nd.find_objects(lab); long = np.zeros(n + 1, bool)
for i, (a, b) in enumerate(box): long[i + 1] = max(a.stop - a.start, b.stop - b.start) > 150
m = nd.binary_dilation(long[lab] & np.pad(dark, 64, mode='wrap'), iterations=6)[64:-64, 64:-64]
print('cracks', sum(long), 'share %.2f %%' % (m.mean() * 100))
w = nd.gaussian_filter(m.astype(np.float32), 2.0, mode='wrap'); w = np.clip(w * 1.6, 0, 1) * (1 - keep); out, left = A.copy(), m.copy()
low = nd.gaussian_filter(np.where(m[..., None], 0, A), (24, 24, 0), mode='wrap') / np.maximum(nd.gaussian_filter((~m).astype(np.float32), 24, mode='wrap'), 1e-3)[..., None]      # brightness of the place without the crack
fill, have = np.zeros_like(A), np.zeros(m.shape, bool)
for dy, dx in ((57, 23), (-61, 31), (83, -47), (-97, -29), (131, 71), (-151, 53)):      # the grain of a place close by that has none
    s, sm = np.roll(A, (dy, dx), (0, 1)), np.roll(nd.binary_dilation(m, iterations=6), (dy, dx), (0, 1)); sl = np.roll(low, (dy, dx), (0, 1)); ok = ~have & ~sm; fill[ok] = (s - sl + low)[ok]; have |= ok
out = A * (1 - w[..., None]) + np.where(have[..., None], fill, low) * w[..., None]
r = Image.fromarray(np.clip(out + .5, 0, 255).astype(np.uint8), 'RGBA'); r = r if im.mode == 'RGBA' else r.convert('RGB'); r.save(dst, 'WEBP', quality=78, method=5, alpha_quality=72, exact=True)
