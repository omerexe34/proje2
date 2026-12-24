"""The small waves of the harbour water (src/render/sea.js) as one picture that repeats without a seam, 8 m wide:
red, green = slope along x and z (0.5 = flat, 0 and 1 = 0.7), blue = broken foam (how long a fleck of it holds out while the foam thins).
  python tools/bake/sea_tile.py [assets/tiles/liman/waves.webp] [quality=86] [n=512] [wind=0.17] [view=picture.png]
The waves come from a spectrum of a light breeze over a short stretch of water (crests every 1.2 m, every shorter length has its share down to 8 cm) plus what the quay throws back from other sides, with sharp crests and flat
troughs as real ones have. wind: how steep they are (root of the mean square). The page looks the picture up at three sizes that drift in different directions."""
import os, sys
import numpy as np
from PIL import Image
L = 8.0


def spectrum(n, peak, spread, rest, seed):
    r = np.random.default_rng(seed); k = np.fft.fftfreq(n, L / n) * 2 * np.pi; kx, ky = np.meshgrid(k, k); q = np.hypot(kx, ky); q[0, 0] = 1; kp = 2 * np.pi / peak
    a = np.arctan2(ky, kx); way = rest + (1 - rest) * np.cos(a / 2) ** (2 * spread); s = q ** -4.5 * np.exp(-1.25 * (kp / q) ** 2) * way * np.exp(-(q / 70) ** 2); s[0, 0] = 0
    h = np.fft.ifft2((r.normal(size=(n, n)) + 1j * r.normal(size=(n, n))) * np.sqrt(s)) * n; H = np.fft.fft2(h.real); return H, kx, ky, q


def bilinear(a, x, y):
    n = a.shape[0]; i, j = np.floor(x).astype(int), np.floor(y).astype(int); u, v = x - i, y - j; i0, i1, j0, j1 = i % n, (i + 1) % n, j % n, (j + 1) % n
    return (a[j0, i0] * (1 - u) + a[j0, i1] * u) * (1 - v) + (a[j1, i0] * (1 - u) + a[j1, i1] * u) * v


def waves(n, wind, seed=5):
    H = 0
    for peak, spread, rest, turn, w in ((1.25, 5, .10, 0, 1.0), (.62, 3, .25, 1, .55)):      # the breeze, and shorter waves that run across it
        h, kx, ky, q = spectrum(n, peak, spread, rest, seed + turn); H = H + (np.fft.fft2(np.rot90(np.fft.ifft2(h).real, turn)) if turn else h) * w
    inv = lambda F: np.fft.ifft2(F).real; h = inv(H); sx, sy = inv(1j * kx * H), inv(1j * ky * H); g = wind / np.sqrt((sx ** 2 + sy ** 2).mean()); H = H * g; h = h * g
    # crests: every point moves towards the next crest (Gerstner); looked up backwards
    dx, dy = inv(-1j * kx / q * H) * 1.15, inv(-1j * ky / q * H) * 1.15; X, Y = np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float)); x, y, p = X.copy(), Y.copy(), n / L
    for _ in range(12): x, y = X - bilinear(dx, x, y) * p, Y - bilinear(dy, x, y) * p
    z = bilinear(h, x, y); return z, (np.roll(z, -1, 1) - np.roll(z, 1, 1)) * p / 2, (np.roll(z, -1, 0) - np.roll(z, 1, 0)) * p / 2


def froth(n, seed=11):
    """Broken foam: flecks of all sizes, thinned out by bubbles. As ranks 0 … 1: above a threshold q lies the share 1 - q of the water."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed); f = np.fft.fftfreq(n) * n; q = np.hypot(*np.meshgrid(f, f)); q[0, 0] = 1; F = np.fft.ifft2(np.fft.fft2(r.normal(size=(n, n))) * q ** -1.05 * np.exp(-(q / 130) ** 2) * (1 - np.exp(-(q / 9) ** 4))).real; F /= F.std()
    g = (np.arange(n) + .5) / n; X, Y = np.meshgrid(g, g); P = np.stack([X.ravel(), Y.ravel()], 1); B = np.zeros(n * n)
    for m, w, k in ((1600, .66, 1.0), (5000, .64, .9), (16000, .62, .6)):
        e = round(m ** .5); c = (np.stack(np.meshgrid(np.arange(e), np.arange(e)), -1).reshape(-1, 2) + .5 + .95 * (r.random((e * e, 2)) - .5)) / e; c = np.concatenate([c + (i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]); c = c[((c > -.1) & (c < 1.1)).all(1)]; d = cKDTree(c).query(P)[0] * e; B = np.maximum(B, k * np.clip(1 - (d / w) ** 2, 0, 1) * (r.random() + .5))
    v = gaussian_filter(F - 1.15 * B.reshape(n, n), .9, mode='wrap'); o = np.empty(n * n); o[np.argsort(v.ravel())] = (np.arange(n * n) + .5) / (n * n); return o.reshape(n, n)


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); f = next((a for a in sys.argv[1:] if '=' not in a), 'assets/tiles/liman/waves.webp'); n = int(o.get('n', 512)); wind = float(o.get('wind', .17)); z, sx, sy = waves(2 * n, wind); half = lambda a: a.reshape(n, 2, n, 2).mean((1, 3)); sx, sy, z = half(sx), half(sy), half(z); fo = froth(n)
    a = np.stack([.5 + sx / 1.4, .5 + sy / 1.4, fo], -1); im = Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)); im.save(f, quality=int(o.get('quality', 86)), method=6); b = np.asarray(Image.open(f).convert('RGB'), float) / 255
    print(f'{f}: {os.path.getsize(f)} bytes, slope {np.sqrt((sx ** 2 + sy ** 2).mean()):.3f} (steepest {np.hypot(sx, sy).max():.2f}), heights ±{z.std() * 100:.1f} cm, error of the packing {np.abs(b - a.clip(0, 1)).mean((0, 1)).round(4)}')
    if o.get('view'): Image.fromarray(np.concatenate([np.repeat((np.clip(a[..., i], 0, 1) * 255).astype(np.uint8)[..., None], 3, -1) for i in range(3)], 1)).save(o['view'])


if __name__ == '__main__': main()
