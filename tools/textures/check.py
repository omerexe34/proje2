"""Checks the finished texture set in assets/textures: completeness, sizes, value ranges, seams; writes 4x4 sheets.

    $PY tools/textures/check.py                     # table for all textures + total size, exit code 1 when something is wrong
    $PY tools/textures/check.py --sheets [names]    # also <scratch>/<name>_tiled.png (4x4 at 1024 px: albedo | lit) and an overview of all
    $PY tools/textures/check.py --engine [names]    # prints the tools/shot.mjs commands for the pictures in the real engine

Columns: size of c/n/r in KB; mean and 1..99 % range of the albedo (sRGB); mean normal z and tilt of the mean normal (degrees, should be
about 0); means of AO, roughness (as stored, the engine multiplies it by LIB.rough) and height; seam = jump across the tile
border over the biggest jump between neighbouring lines inside the tile (see seams(); up to about 1 = no seam).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import texkit as tk

LIMIT = 9_000_000


def seams(name):
    """Jump across the border over the biggest jump between two neighbouring rows / columns (mean over the line), worst of c, n, r and
    both directions: up to about 1 = seamless. Uses the lossless maps when they are cached in <scratch>/final. The WebP files are
    measured on a grid of 2 pixels: lossy WebP stores colour differences at half resolution, which smooths the inside of the tile but
    not its border, so that neighbouring single pixels would show a seam where there is none."""
    worst = 0
    for k in 'cnr':
        p = os.path.join(tk.SCRATCH, 'final', f'{name}_{k}.png'); raw = os.path.exists(p)
        a = np.asarray(Image.open(p if raw else os.path.join(tk.OUT, f'{name}_{k}.webp')).convert('RGB'), np.float32)
        if not raw: a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, 3).mean((1, 3))
        for ax in (0, 1):
            inner = np.abs(np.diff(a, axis=ax)).mean((1 - ax, 2)); border = np.abs(np.take(a, 0, ax) - np.take(a, -1, ax)).mean()
            worst = max(worst, float(border / (inner.max() + .5)))
    return worst


def main():
    args = sys.argv[1:]; names = [a for a in args if not a.startswith('--')] or list(tk.LIB); total = 0; bad = []
    if '--engine' in args:
        for env in ('day', 'sunset'):
            for i in range(0, len(names), 4):
                g = names[i:i + 4]; cams = ','.join('a' * (3 * len(g)))
                print(f'node tools/shot.mjs "dev/viewer.html?hook=dev/texture_check.js&tex={",".join(g)}&view=game,close,graze&cams={cams}&cols=3&env={env}" {tk.SCRATCH}/engine_{env}_{i // 4}.png --wait window.__ready --size 1950x{360 * len(g)}')
        return 0
    print(f'{"name":12s} {"c / n / r KB":>17s}  {"albedo mean":>13s}  {"p1 .. p99 (luma)":>16s}  {"nz":>4s} {"tilt":>5s}  {"ao":>4s} {"rough":>5s} {"height":>6s}  seam')
    for n in names:
        p = [os.path.join(tk.OUT, f'{n}_{k}.webp') for k in 'cnr']; miss = [q for q in p if not os.path.exists(q)]
        if miss: bad.append(f'{n}: missing {miss}'); print(n, 'MISSING'); continue
        size = [os.path.getsize(q) for q in p]; total += sum(size); dim = [Image.open(q).size for q in p]
        if dim != [(1024, 1024), (1024, 1024), (512, 512)]: bad.append(f'{n}: wrong dimensions {dim}')
        al, N, ao, ro, h = tk.load(n); c = tk.srgb(al) * 255; l = c @ np.array([.2126, .7152, .0722]); m = c.reshape(-1, 3).mean(0); lo, hi = np.percentile(l, [1, 99])
        nm = N.reshape(-1, 3).mean(0); tilt = np.degrees(np.arccos(nm[2] / np.linalg.norm(nm))); s = seams(n); hr = np.percentile(h, [1, 99])
        if s > 1.2: bad.append(f'{n}: visible seam ({s:.2f})')
        if tilt > 1.5: bad.append(f'{n}: normals lean by {tilt:.1f} degrees')
        if lo < 20 or hi > 245: bad.append(f'{n}: albedo out of range {lo:.0f}..{hi:.0f}')
        if hr[1] - hr[0] < .7: bad.append(f'{n}: height does not use the full range {hr}')
        print(f'{n:12s} {" / ".join(str(v // 1000) for v in size):>17s}  {"(%d,%d,%d)" % tuple(m.round()):>13s}  {lo:6.0f} .. {hi:3.0f}    {N[..., 2].mean():.2f} {tilt:4.1f}  {ao.mean():.2f}  {ro.mean():.2f}   {h.mean():.2f}   {s:.2f}')
        if '--sheets' in args: tk.tiled(n)
    print(f'total {total / 1e6:.2f} MB (limit {LIMIT / 1e6:.0f} MB, {len(names)} textures)')
    if total > LIMIT: bad.append(f'too big: {total / 1e6:.2f} MB')
    if '--sheets' in args:
        T = 480; k = min(4, len(names)); rows = -(-len(names) // k); im = Image.new('RGB', (T * k, T * rows))
        for i, n in enumerate(names): im.paste(Image.open(os.path.join(tk.SCRATCH, f'{n}_tiled.png')).crop((1024, 0, 2048, 1024)).resize((T - 4, T - 4), Image.LANCZOS), (i % k * T, i // k * T))
        im.save(os.path.join(tk.SCRATCH, 'overview.png')); print(os.path.join(tk.SCRATCH, 'overview.png'))
    for b in bad: print('PROBLEM', b)
    return 1 if bad else 0


if __name__ == '__main__': sys.exit(main())
