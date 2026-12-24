"""Ground of a container yard in steady rain as one picture that repeats without a seam, 16 m wide (src/render/terraces.js, trail Tersane): dark wet slabs with tar in every second joint, tracks of lorries, oil, rust and standing
water with the bright sky in it. The yard has no puddles of its own from render/wet.js (it lies outside the light strip), so they are painted here. The lowest 22 % (3.5 m) hold no water and no tracks: walls take their picture there.
  python tools/bake/yard_tile.py [assets/tiles/liman/yard.webp] [quality=60] [n=2048] [view=picture.jpg]        made from assets/tiles/liman/concrete.webp"""
import os, sys
import numpy as np
from PIL import Image
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../..')); L = 16.0
step = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
mix = lambda a, b, k: a + (b - a) * (k[..., None] if np.ndim(k) == 2 and np.ndim(a) == 3 else k)


def noise(n, size, seed, fall=1.9, ax=1.0, az=1.0):
    """Clouds that repeat after L metres: 0 … 1, evenly spread; size: metres of the largest ones, ax, az: longer along x or z."""
    k = np.fft.fftfreq(n, 1 / n); kx, kz = np.meshgrid(k * ax, k * az); q = np.hypot(kx, kz); q[0, 0] = 1; lo = L / size; a = q ** -fall * (q >= lo * .5) * np.exp(-(q / (n * .3)) ** 2); a[0, 0] = 0
    v = np.fft.ifft2(np.fft.fft2(np.random.default_rng(seed).normal(size=(n, n))) * a).real; s = np.sort(v[::7, ::7].ravel()); return np.interp(v, s, np.linspace(0, 1, len(s))).astype(np.float32)


def main():
    opt = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); out = next((a for a in sys.argv[1:] if '=' not in a), os.path.join(ROOT, 'assets/tiles/liman/yard.webp')); n = int(opt.get('n', 2048)); r = np.random.default_rng(7); m = n / L; one = round(2 * m)
    src = np.asarray(Image.open(os.path.join(ROOT, 'assets/tiles/liman/concrete.webp')).convert('RGB').resize((2 * one, 2 * one), Image.LANCZOS), np.float32) / 255; c = np.zeros((n, n, 3), np.float32)
    # 64 slabs of two metres, each one of the four of the road's picture, turned over at random (the joints lie on their borders)
    for j in range(8):
        for i in range(8): a, b = r.integers(0, 2, 2); s = src[b * one:(b + 1) * one, a * one:(a + 1) * one]; s = s[:, ::-1] if r.random() < .5 else s; s = s[::-1] if r.random() < .5 else s; c[j * one:(j + 1) * one, i * one:(i + 1) * one] = s * r.uniform(.86, 1.10)
    X, Y = np.meshgrid((np.arange(n) + .5) / m, L - (np.arange(n) + .5) / m); wall = Y < 3.55      # Y: up in the picture
    big, mid, fine = noise(n, 6, 1, 2.0), noise(n, 1.6, 2, 1.7), noise(n, .3, 3, 1.2); grey = c.mean(2, keepdims=True); c = grey + (c - grey) * .8; c = np.clip((c - .62) * 1.35 + .62, 0, 1)
    wet = np.array((.470, .476, .492), np.float32) * (.80 + .28 * big + .20 * mid)[..., None]; c = c * wet * (.94 + .12 * fine)[..., None]
    # joints: tar in every second one, the others darker than on a dry day
    d = lambda v, p: np.abs((v + p / 2) % p - p / 2); wob = (noise(n, .8, 4, 1.4) - .5) * .02; tar = np.minimum(d(X + wob, 4), d(Y + wob, 4)); thin = np.minimum(d(X, 2), d(Y, 2)); c *= (1 - .42 * step(thin, .035, .010))[..., None]; c = mix(c, np.array((.115, .118, .125), np.float32), step(tar, .030, .020) * .95)
    # lorry tracks along the yard, two and two
    low = np.zeros((n, n), np.float32); rub = np.zeros((n, n), np.float32)
    for z0, a, ph, w in ((5.6, .22, .4, 1.0), (9.9, .5, 2.1, .8), (13.6, .3, 4.0, .9)):
        for s_ in (-.98, .98): e = Y - (z0 + s_ + a * np.sin(2 * np.pi * X / L + ph) + .12 * np.sin(4 * np.pi * X / L + ph * 2)); band = step(np.abs(e), .24, .12); rib = .72 + .28 * (np.abs(((X * 7.0 + np.abs(e) * 9) % 1) - .5) > .17); rub = np.maximum(rub, band * w * rib * step(mid * .5 + big * .5, .22, .75)); low += .16 * step(np.abs(e), .55, .05)
    rub *= ~wall; c *= (1 - .30 * np.clip(rub, 0, 1))[..., None]
    # oil under parked lorries, rust that ran off the boxes, grit
    for i in range(16): x, y, q = r.uniform(0, L), r.uniform(4.2, L), r.uniform(.10, .42); e = np.hypot(d(X - x, L), d(Y - y, L) * 1.25) + (mid - .5) * .30; c = mix(c, c * np.array((.40, .41, .46), np.float32), step(e, q, q * .45) * .85)
    ru = step(noise(n, 1.4, 8, 1.7, 1.0, .30), .86, 1.02) * step(big, .45, .85); c = mix(c, c * np.array((1.10, .88, .70), np.float32), ru * .8); gr = (noise(n, .05, 9, .4) > .986) & (big > .4); c = mix(c, np.full(3, .50, np.float32), gr * .35)
    # standing water: in the hollows, along the tracks and joints
    h = .62 * noise(n, 3.6, 11, 2.3, .72, 1.25) + .24 * big + .14 * mid + .05 * (fine - .5) - low - .06 * step(tar, .5, 0); h[wall] += 1; edge = step(Y, 3.55, 4.6); h += .5 * (1 - edge) * (Y >= 3.55); t = np.quantile(h[~wall], .27)
    damp = step(h, t + .16, t + .01); c *= (1 - .26 * damp)[..., None]; pool = step(h, t + .012, t - .012); deep = step(h, t - .01, t - .16); sky = np.array((.775, .800, .830), np.float32) * (.80 + .16 * noise(n, 5, 12, 2.6, .5, 2.0) + .10 * deep)[..., None]
    rip = np.zeros((n, n), np.float32)
    for i in range(520):                                                     # rings of the drops
        x, y, q = r.uniform(0, n), r.uniform(0, n), r.uniform(.035, .15) * m; k = int(q + 4); ix, iy = np.arange(int(x) - k, int(x) + k + 1), np.arange(int(y) - k, int(y) + k + 1); gx, gy = np.meshgrid(ix - x, iy - y); e = np.hypot(gx, gy); rip[np.ix_(iy % n, ix % n)] += np.exp(-((e - q) / (.011 * m)) ** 2) * r.uniform(.4, 1.0) * np.sign(gx + gy + 1e-6)
    sky = sky * (1 + .13 * rip + .05 * (fine - .5))[..., None]; c = mix(c, c * .55 + sky * (.40 + .16 * deep)[..., None], pool * .97); rim = step(np.abs(h - t - .004), .014, .002); c *= (1 - .22 * rim)[..., None]
    a = (np.clip(c, 0, 1) * 255 + .5).astype(np.uint8); Image.fromarray(a).save(out, quality=int(opt.get('quality', 60)), method=6); print(out, a.shape, os.path.getsize(out), 'bytes, mean', a.reshape(-1, 3).mean(0).round(1), 'water', round(float(pool.mean()), 3))
    if 'view' in opt: Image.fromarray(a).resize((1000, 1000), Image.LANCZOS).save(opt['view'], quality=88)


if __name__ == '__main__': main()
