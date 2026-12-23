"""One contact sheet of freshly baked models, each from a few places: views(models, 'sheet.jpg', {'name': [(az, el, k), …]}). az: 0 = from the street, -60 = from behind the rider; el: degrees up; k: distance in sizes of the
model; or ((x, y, z), (x, y, z)[, fov]): eye and target in metres."""
import math, os, tempfile

import numpy as np
from PIL import Image, ImageDraw

from bake import show

FAR = [(-52, 16, 1.0), (-20, 10, 0.55)]


def views(ms, path, cams=None, size=(620, 560), cols=4, bg='#8f959b'):
    cells = []
    for m in ms:
        lo, hi = (np.asarray(v, float) for v in m.box); c, s = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
        for v in (cams or {}).get(m.name, FAR):
            fov = 44
            if np.ndim(v[0]): eye, at = v[0], v[1]; fov = v[2] if len(v) > 2 else 50
            else: a, e = math.radians(v[0]), math.radians(v[1]); d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)]); eye, at = c + d * (s * v[2] * 1.15 + 0.2), c
            f = os.path.join(tempfile.gettempdir(), 'view_%d.png' % os.getpid()); show([m], f, eye=tuple(eye), at=tuple(at), fov=fov, size=size, bg=bg, aa=2); im = Image.open(f).convert('RGB'); ImageDraw.Draw(im).text((6, 4), f'{m.name} {len(m.tri)} triangles, {getattr(m, "dens", 0):.0f} px/m', fill='#000'); cells.append(im)
    n = len(cells); W, H = size; S = Image.new('RGB', (min(cols, n) * (W + 4), -(-n // cols) * (H + 4)), '#fff')
    for i, im in enumerate(cells): S.paste(im, (i % cols * (W + 4), i // cols * (H + 4)))
    S.save(path, quality=88); print('sheet', path, flush=True)
