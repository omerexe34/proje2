"""Puts a sky picture into pictures of a ride that were taken with plates (tools/try/horizon.mjs … plates=1): a new far world is seen as the rider sees it, without the game.

    python tools/bake/plate.py balat picture.png|webp out.jpg [from=folder] [k=0,2,5] [area=68,112,-20,18] [w=412]
area: the picture has straight angles (far.py --win); without it the picture is a finished sky and lies as skyArea of far.py's full circle says (area=game: the numbers of the trail in src/render/biomes)."""
import json, os, re, sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sky as SKY  # noqa: E402
from look import ROOT  # noqa: E402

def opt(n, d=None): return next((v.split('=', 1)[1] for v in sys.argv if v.startswith(n + '=')), d)


def main():
    name, pic, out = sys.argv[1:4]; D = opt('from', os.path.join(ROOT, 'tmp', 'made')); J = json.load(open(f'{D}/hz_{name}.json')); K_ = [int(v) for v in opt('k', ','.join(map(str, range(len(J))))).split(',')]; W = int(opt('w', 412)); im = np.asarray(Image.open(pic).convert('RGB'), np.float32); a = opt('area')
    if a and a != 'game': SKY.A0, SKY.A1, SKY.E0, SKY.E1 = map(float, a.split(','))
    elif not a: SKY.A0, SKY.A1 = -130., 230.; SKY.AM, SKY.EM = SKY.ROUND
    h, w = im.shape[:2]; S = []
    for k in K_:
        base = Image.open(f'{D}/hz_{name}_{k}_base.jpg').convert('RGB'); H = round(W * base.height / base.width); b = np.asarray(base.resize((W, H), Image.LANCZOS), np.float32); m = np.asarray(Image.open(f'{D}/hz_{name}_{k}_sky.png').convert('L').resize((W, H), Image.LANCZOS), np.float32)[..., None] / 255; M, P = (np.array(J[k][q]).reshape(4, 4).T for q in ('cam', 'proj')); n = 2; X, Y = np.meshgrid((np.arange(W * n) + .5) / (W * n) * 2 - 1, 1 - (np.arange(H * n) + .5) / (H * n) * 2); d = np.stack([(X + P[0, 2]) / P[0, 0], (Y + P[1, 2]) / P[1, 1], -np.ones_like(X)], -1).reshape(-1, 3) @ M[:3, :3].T; d /= np.linalg.norm(d, axis=1, keepdims=True)
        u, v = SKY.spot(np.column_stack([d[:, 0], -d[:, 2], d[:, 1]]), w, h); u, v = np.clip(u - .5, 0, w - 1.01), np.clip(v - .5, 0, h - 1.01); i, j = u.astype(int), v.astype(int); u, v = (u - i)[:, None], (v - j)[:, None]; c = (im[j, i] * (1 - u) + im[j, i + 1] * u) * (1 - v) + (im[j + 1, i] * (1 - u) + im[j + 1, i + 1] * u) * v; c = c.reshape(H, n, W, n, 3).mean((1, 3)); S.append(np.clip(b + m * c, 0, 255).astype(np.uint8))
    Image.fromarray(np.concatenate(S, 1)).save(out, quality=88); print(out, len(S), S[0].shape)


if __name__ == '__main__': main()
