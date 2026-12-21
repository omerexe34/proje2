"""Lettering for signs, posters, banners and graffiti, with the game's own fonts (Turkish characters included).

    im = canvas(512, 128, '#1f5f4a'); write(im, 'KAHVALTI SALONU', (256, 64), 84, '#f6f1e4', font='BarlowCondensed-700'); sign = S.printed('sign_x', art(im))
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from look import ROOT, lin

FONTS = os.path.join(ROOT, 'assets', 'fonts')
_cmap, _font = {}, {}


def _files(name): return [os.path.join(FONTS, f'{name}-{p}.woff2') for p in ('latin', 'latin-ext')]


def _has(path, ch):
    if path not in _cmap:
        from fontTools.ttLib import TTFont
        _cmap[path] = set(TTFont(path).getBestCmap())
    return ord(ch) in _cmap[path]


def _get(path, size):
    k = (path, size)
    if k not in _font:
        import io
        from fontTools.ttLib import TTFont
        t = TTFont(path); t.flavor = None; f = io.BytesIO(); t.save(f); f.seek(0); _font[k] = ImageFont.truetype(f, size)
    return _font[k]


def width(text, size, font='BarlowCondensed-700', spacing=0): a = _files(font); return sum(_get(a[0] if _has(a[0], c) else a[1], size).getlength(c) + spacing for c in text) - spacing


def canvas(w, h, bg=None): return Image.new('RGBA', (w, h), (0, 0, 0, 0) if bg is None else bg)


def write(im, text, xy, size, color, font='BarlowCondensed-700', anchor='mm', spacing=0, max_width=None, stroke=0, stroke_color=None):
    """Draws a line of text; anchor like PIL ('mm' = centred, 'lm' = left). Shrinks to max_width."""
    if max_width: size = int(min(size, size * max_width / max(1, width(text, size, font, spacing))))
    a = _files(font); d = ImageDraw.Draw(im); w = width(text, size, font, spacing); x = xy[0] - (w / 2 if anchor[0] == 'm' else w if anchor[0] == 'r' else 0)
    for c in text: f = _get(a[0] if _has(a[0], c) else a[1], size); d.text((x, xy[1]), c, fill=color, font=f, anchor='l' + ('m' if anchor[1] == 'm' else anchor[1]), stroke_width=stroke, stroke_fill=stroke_color); x += f.getlength(c) + spacing
    return im


def art(im):
    """PIL picture → linear RGBA array for surf.printed()."""
    a = np.asarray(im.convert('RGBA'), np.float32) / 255; return np.dstack([lin(a[..., :3]), a[..., 3]])
