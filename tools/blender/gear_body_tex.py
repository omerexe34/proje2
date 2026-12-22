"""Paint atlas of the body gear: like gear_head_tex.Paint, but any size, with charts in millimetres, fixed dark fabric (alpha 0) and steel (metal channel)."""
import io, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi
from gear_head_geo import poly_dist  # noqa: F401
from gear_head_glb import Tex
from gear_head_tex import RAD, Paint, cells, goat_polys, noise, normal_map, sm, text_polys


class TexA(Tex):
    """Image with alpha channel, lossless."""
    def bytes(self):
        if self._b is None: f = io.BytesIO(); self.img.convert('RGBA').save(f, 'WEBP', lossless=True, quality=100, method=6, exact=True); self._b = f.getvalue()
        return self._b


class Atlas(Paint):
    """codes: 0..3 = paint colours, 'k' = dark fabric / black plastic that keeps its colour, 'm' = bright metal."""
    def __init__(self, w, h, s=2.0, ss=3, rough=0.42):
        self.W, self.H, self.s, self.ss = w, h, s, ss; n = (w * ss, h * ss); self.ch = {k: Image.new('L', n, 0) for k in 'RGB'}; self.ch['A'] = Image.new('L', n, 255); self.ch['rough'] = Image.new('L', n, int(rough * 255)); self.ch['metal'] = Image.new('L', n, 0)
        self.h = np.zeros((h, w), np.float32); self.occ = np.ones((h, w), np.float32); self.charts = {}; self.size = None

    def chart(self, name, x, y, k=1.0):
        """Chart whose point (0, 0) lies at x, y millimetres from the top left corner of the atlas; k = scale. -> uv function"""
        self.charts[name] = (x * self.s, y * self.s, k * self.s); return self.uv(name)

    def tf(self, name):
        x, y, s = self.charts[name]; return lambda q: np.stack([x + np.asarray(q, float)[..., 0] * s, y - np.asarray(q, float)[..., 1] * s], -1)

    def uv(self, name):
        f = self.tf(name); return lambda q: f(np.asarray(q, float)) / [self.W, self.H]

    # ---- shapes
    def img(self, name, polys, cut=(), width=None, closed=True):
        """Coverage image (supersampled) of polygons or lines (width in mm)."""
        im = Image.new('L', (self.W * self.ss, self.H * self.ss), 0); d = ImageDraw.Draw(im); f = self.tf(name); k = self.charts[name][2]
        for p in polys:
            q = [tuple(x) for x in f(p) * self.ss]
            if width is None: d.polygon(q, fill=255)
            else: d.line(q + (q[:2] if closed else []), fill=255, width=max(1, int(round(width * k * self.ss))), joint='curve')
        for p in cut: d.polygon([tuple(x) for x in f(p) * self.ss], fill=0)
        return im

    def put(self, im, code, rough=None):
        """Paints a coverage image with a colour code."""
        v = dict(R=255 if code in (1, 'k') else 0, G=255 if code == 2 else 0, B=255 if code == 3 else 0, A=0 if code == 'k' else 255, metal=255 if code == 'm' else 0)
        if rough is not None: v['rough'] = int(rough * 255)
        for c, x in v.items(): self.ch[c].paste(x, (0, 0), im)
        return im

    def small(self, im): return np.asarray(im.resize((self.W, self.H), Image.BOX), np.float32) / 255

    def lift(self, im, mm, soft=0.5):
        """Raises (or sinks) the relief under a coverage image; soft = width of the slope in mm."""
        a = self.small(im); self.h += mm * ndi.gaussian_filter(a, max(0.3, soft * self.s * 0.5)); return im

    def fill(self, name, poly, code, rough=None, mm=0, soft=0.5, cut=()):
        im = self.put(self.img(name, [poly], cut), code, rough)
        if mm: self.lift(im, mm, soft)
        return im

    def line(self, name, pts, w, code=None, mm=0.0, rough=None, closed=False, soft=0.5):
        im = self.img(name, [pts], width=w, closed=closed)
        if code is not None: self.put(im, code, rough)
        if mm: self.lift(im, mm, soft)
        return im

    def stitch(self, name, pts, code='k', closed=True, step=4.6, dash=3.1, w=0.9, seat=True):
        """Seam: a shallow furrow with raised thread dashes."""
        p = np.asarray(pts, float); p = np.vstack([p, p[:1]]) if closed else p; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(1, int(l[-1] / step)); g = lambda s: np.stack([np.interp(s, l, p[:, i]) for i in (0, 1)], -1)
        if seat: self.lift(self.img(name, [p], width=2.2, closed=False), -0.35, 0.8)
        seg = [g(np.array([i, i + .5, i + dash / step]) * l[-1] / n) for i in range(n)]; im = self.img(name, seg, width=w, closed=False); self.put(im, code, 0.8); self.lift(im, 0.45, 0.4)

    def logo(self, name, c, size, code=3, mm=0.5, ang=0.0, rough=0.35, squash=1.0):
        fill, cut = goat_polys(); a = ang * RAD; R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); f = lambda p: (np.asarray(p) * [squash, 1] * size) @ R.T + np.asarray(c, float); im = self.img(name, [f(p) for p in fill], [f(p) for p in cut])
        if code is not None: self.put(im, code, rough)
        if mm: self.lift(im, mm, 0.6)

    def word(self, name, s, c, h, code=3, mm=0.4, ang=0.0, rough=0.35, stretch=1.0, slant=0.18, flip=False):
        polys, w = text_polys(s, slant); a = ang * RAD; R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); im = self.img(name, [((p - [w * .5 + slant / 2, 0.5]) * [h * stretch, h]) @ R.T + np.asarray(c, float) for p in polys])
        if code is not None: self.put(im, code, rough)
        if mm: self.lift(im, mm, 0.6)
        return w * h * stretch

    # ---- materials inside a coverage image
    def _grid(self): return np.mgrid[0:self.H, 0:self.W].astype(np.float32) + 0.5

    def airmesh(self, im, pitch=4.4, depth=0.9, dark=0.5):
        """Spacer fabric with hexagonal eyelets."""
        a = self.small(im); y, x = self._grid(); p = pitch * self.s; r = np.array([1.0, math.sqrt(3)]) * p; q = np.stack([x, y], -1); u = q % r - r / 2; v = (q - r / 2) % r - r / 2; d = np.sqrt(np.minimum((u * u).sum(-1), (v * v).sum(-1))) / self.s; hole = 1 - sm(pitch * .20, pitch * .36, d)
        self.h -= a * depth * hole; self.occ *= 1 - a * dark * hole; self.rough_add(a * (0.86 - self.small(self.ch['rough']))); return im

    def knit(self, im, pitch=1.6, depth=0.18):
        a = self.small(im); y, x = self._grid(); k = 2 * math.pi / (pitch * self.s); w = np.cos(k * (x + np.abs((y / (pitch * self.s) % 2) - 1) * pitch * self.s * .5)) * 0.6 + 0.4 * np.cos(k * y * .5); n = noise((self.H, self.W), 1.0, 5) * .25; self.h += a * depth * (w + n); self.occ *= 1 - a * 0.10 * (1 - w); self.rough_add(a * (0.88 - self.small(self.ch['rough']))); return im

    def ribs(self, im, pitch=3.0, depth=0.5, ang=90.0):
        """Elastic ribbing."""
        a = self.small(im); y, x = self._grid(); t = (x * math.cos(ang * RAD) + y * math.sin(ang * RAD)) * 2 * math.pi / (pitch * self.s); self.h += a * depth * (0.5 + 0.5 * np.cos(t)); self.occ *= 1 - a * .22 * (0.5 - 0.5 * np.cos(t)); return im

    def grain(self, im, mm=0.05, cell=1.4):
        """Fine moulded texture of technical plastic."""
        a = self.small(im); self.h += a * mm * noise((self.H, self.W), cell * self.s * .35, 8); return im

    def carbon(self, im, tow=2.6, depth=0.07, gloss=(0.20, 0.34)):
        a = self.small(im); y, x = self._grid(); t0 = tow * self.s; u, v = (x + y) / t0 * .7071, (y - x) / t0 * .7071; i, j = np.floor(u).astype(int), np.floor(v).astype(int); warp = ((i + j) % 4) < 2; t = np.where(warp, u - i - .5, v - j - .5); self.h += a * depth * (1 - np.abs(2 * t) ** 2.2); r = self.small(self.ch['rough']); self.rough_add(a * (np.where(warp, *gloss) - r)); self.occ *= 1 - a * (0.34 * np.abs(2 * t) ** 3 + np.where(warp, 0.0, 0.30)); return im

    def rough_add(self, d):
        r = np.clip(self.small(self.ch['rough']) + d, 0.04, 1); self.ch['rough'] = Image.fromarray((r * 255).astype(np.uint8)).resize((self.W * self.ss, self.H * self.ss), Image.NEAREST)

    def screw(self, name, c, r=4.5):
        """Painted screw: washer groove, steel head, hex socket."""
        a = np.linspace(0, 2 * math.pi, 28, endpoint=False); o = np.stack([np.cos(a), np.sin(a)], 1); c = np.asarray(c, float); six = np.stack([np.cos(a[::1][:0]), np.sin(a[:0])], 1) if False else np.stack([np.cos(np.arange(6) * math.pi / 3), np.sin(np.arange(6) * math.pi / 3)], 1)
        self.lift(self.fill(name, c + o * r * 1.35, 'k', 0.6), -1.1, 0.6); self.lift(self.fill(name, c + o * r, 'm', 0.3), 1.5, 0.8); self.lift(self.fill(name, c + six * r * .52, 'k', 0.7), -1.6, 0.5)

    def shade(self, name, polys, reach=7.0, k=0.6, drop=None):
        """Soft contact shadow on whatever lies around raised plates (their own area stays clean)."""
        m = self.small(self.img(name, polys)) > 0.5; d = ndi.distance_transform_edt(~m) / self.s; box = d < reach * 4; self.occ *= np.where(m, 1, 1 - np.where(box, k * np.exp(-d / reach), 0))

    def wear(self, name, poly, seed=1, n=40, mm=0.05):
        """Fine scratches and duller rims: light traces of use."""
        rng = np.random.default_rng(seed); lo, hi = np.min(poly, 0), np.max(poly, 0); L = []
        for _ in range(n): c = lo + rng.random(2) * (hi - lo); a = rng.normal(0.6, 0.5); l = rng.uniform(3, 14); L.append(np.array([c, c + l * np.array([math.cos(a), math.sin(a)]) * .5 + rng.normal(0, .6, 2), c + l * np.array([math.cos(a), math.sin(a)])]))
        m = self.small(self.img(name, [poly])); s = self.small(self.img(name, L, width=0.35, closed=False)) * m; rim = m * np.exp(-ndi.distance_transform_edt(m > .5) / self.s / 1.6); self.h -= s * mm; self.rough_add(0.22 * s + 0.16 * rim + 0.035 * m * noise((self.H, self.W), 9, seed)); return s

    # ---- output
    def maps(self):
        """-> mask (RGBA), normal, occlusion / roughness / metal"""
        dn = lambda k, s=0.5: np.asarray(self.ch[k].filter(ImageFilter.GaussianBlur(s * self.ss)).resize((self.W, self.H), Image.BOX), np.float32) / 255
        cav = np.clip((ndi.gaussian_filter(self.h, 2.2 * self.s) - self.h) * 0.55, 0, 0.5) + np.clip((ndi.gaussian_filter(self.h, 0.8 * self.s) - self.h) * 0.6, 0, 0.35); occ = np.clip(self.occ * (1 - cav), 0.12, 1)
        return np.stack([dn(k) for k in 'RGBA'], -1), normal_map(self.h, 1 / self.s, 1.0, wrap=False), np.stack([occ, np.clip(dn('rough'), .05, 1), dn('metal')], -1)

    def preview(self, cols=('e8402a', '16181c', 'f4f4f0', 'ffc21a')):
        """Colour picture with fake light, for checking."""
        m, n, o = self.maps(); c = [np.array([int(x[i:i + 2], 16) / 255 for i in (0, 2, 4)]) for x in cols]; a = np.broadcast_to(c[0], (*m.shape[:2], 3)).copy()
        for i in range(3): a += (c[i + 1] - a) * m[..., i:i + 1]
        a = a * m[..., 3:] + 0.13 * (1 - m[..., 3:]); a += (0.72 - a) * o[..., 2:]; l = np.clip((n * 2 - 1) @ np.array([-.4, .5, .77]), 0, 1); return Image.fromarray((np.clip(a * (0.35 + 0.85 * l[..., None]) * o[..., :1], 0, 1) * 255).astype(np.uint8))
