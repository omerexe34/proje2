"""Kit 'mardin', left side walls: on an upright phone the player looks along the street and meets the LEFT END of every house first.
Everything here is built in the frame of a side wall: x (called u) runs from the back of the house (0) to the street corner (D), the wall lies in
y = 0 and looks towards −y. `side(b, x, y1, D)` opens that frame; `turn(holes, D)` gives the openings to block(left=…)."""
import math
import numpy as np
from kit_mardin_parts import *  # noqa: F401,F403
from kit_mardin_parts import BL, BOUG, BMASS, C, H, Mat, S, arch_pts, fbm, lin, mix, nseg, pointed_arch, rand, sample, sc, step  # noqa: F401


def side(b, x, y1): return b.at(x=x, y=y1, rot=-90)


def turn(hs, D): return [(D - h[1], D - h[0], *h[2:]) for h in hs]


# ==================================================================================================== wall finishes
def painted(base, name, x_back, x_front, z0, z1, art, wear=0.45, seed=0):
    """Old mural on masonry: the stone shows through where the paint has gone. x_back, x_front: y of its left and right edge in the model."""
    im = art

    def f(q):
        d = base.f(q); u = (x_back - q.P[:, 1]) / (x_back - x_front); v = (q.P[:, 2] - z0) / (z1 - z0); inn = (u > 0) & (u < 1) & (v > 0) & (v < 1); t = sample(im, np.clip(u, 0, 1), np.clip(v, 0, 1), False, 1.2); n = q.fbm(2.2, 5, 0.66, seed + 1); g = q.fbm(16, 3, 0.6, seed + 2)
        lum = d['c'].mean(1); rel = np.clip(lum / (np.median(lum) + 1e-6), 0.35, 1.15); a = t[:, 3] * inn * (1 - 0.92 * step(n + 0.30 * (g - 0.5), 0.80 - 0.42 * wear, 0.98 - 0.42 * wear)); a = a * step(rel, 0.42, 0.62); d = dict(d); d['c'] = mix(d['c'], sc(t[:, :3], (0.62 + 0.42 * rel) * (0.88 + 0.24 * n)), a * 0.93); p = d.get('paint', 0.0); d['paint'] = np.asarray(p, np.float32) * (1 - a) if np.ndim(p) else np.full(q.n, float(p), np.float32) * (1 - a); return d
    m = Mat(name, f, avg=base.avg, rough=base.rough, spec=base.spec); m.dens = 1.25; return m


def limewash(base, name, z1, color='#8fb4c6', wear=0.45, seed=0, z0=-9.0):
    """Coloured limewash up to the height z1, uneven at its upper edge, washed off in places."""
    A = C(color)

    def f(q):
        d = dict(base.f(q)); n = q.fbm(1.3, 5, 0.66, seed + 5); g = q.fbm(11, 4, 0.62, seed + 6); lum = d['c'].mean(1); rel = np.clip(lum / (np.median(lum) + 1e-6), 0.4, 1.15); top = step(q.z + (n - 0.5) * 0.30, z1 + 0.05, z1 - 0.05) * step(q.z, z0, z0 + 0.05); a = top * (1 - 0.95 * step(n + 0.35 * (g - 0.5), 0.86 - 0.40 * wear, 1.0 - 0.40 * wear)); d['c'] = mix(d['c'], sc(np.broadcast_to(A, (q.n, 3)), (0.66 + 0.34 * rel) * (0.86 + 0.24 * g) * (0.90 + 0.2 * n)), a * 0.90); return d
    return Mat(name, f, avg=base.avg, rough=0.92, spec=0.2)


def soap_ad():
    """Wall painting of the soap maker: a green bar of soap with an olive branch (own design)."""
    import lettering as T
    from PIL import ImageDraw
    W, HH = 900, 720; im = T.canvas(W, HH); d = ImageDraw.Draw(im); d.rounded_rectangle((6, 6, W - 6, HH - 6), 34, fill='#e9dcbd'); d.rounded_rectangle((26, 26, W - 26, HH - 26), 24, outline='#7a3322', width=12); d.rectangle((60, 60, W - 60, 196), fill='#2f5f4a'); T.write(im, 'MEZOPOTAMYA', (W / 2, 130), 128, '#f3e6c4', max_width=W - 160)
    d.polygon([(250, 330), (610, 300), (690, 360), (330, 396)], fill='#a9b56c'); d.polygon([(250, 330), (330, 396), (330, 520), (250, 450)], fill='#6f7f3e'); d.polygon([(330, 396), (690, 360), (690, 484), (330, 520)], fill='#8c9b52'); T.write(im, 'DEFNE', (512, 440), 62, '#eef0cf', max_width=300)
    for i in range(9): x = 120 + i * 22; y = 480 - i * 17 + 6 * math.sin(i); d.ellipse((x - 9 + (i % 2) * 24 - 12, y - 30, x + 9 + (i % 2) * 24 - 12, y + 14), fill='#55763a')
    d.line([(100, 505), (300, 340)], fill='#5a4a2c', width=6); [d.ellipse((x - 14, y - 11, x + 14, y + 17), fill='#3c4a24') for x, y in ((165, 420), (232, 410), (130, 520))]
    for x, y, r in ((742, 330, 26), (786, 290, 17), (770, 388, 14), (735, 268, 12)): d.ellipse((x - r, y - r, x + r, y + r), outline='#5f93a6', width=6)
    T.write(im, 'EL YAPIMI SABUN', (W / 2, 590), 92, '#7a3322', max_width=W - 150); T.write(im, 'taş hanın altında', (W / 2, 658), 44, '#3e5348', font='BarlowCondensed-700', max_width=W - 300); return T.art(im)


def wool_ad():
    """Wall painting of a rug weaver: a kilim with stars and a line of text."""
    import lettering as T
    from PIL import ImageDraw
    W, HH = 640, 860; im = T.canvas(W, HH); d = ImageDraw.Draw(im); d.rectangle((8, 8, W - 8, HH - 8), fill='#e6d6b2'); d.rectangle((40, 40, W - 40, 600), fill='#9c3a2b'); d.rectangle((66, 66, W - 66, 574), outline='#e6c98a', width=10)
    for i in range(3):
        for j, r in enumerate((104, 72, 40)): c = ('#23506b', '#e2b45a', '#9c3a2b')[j]; y = 156 + i * 164; d.polygon([(W / 2 - r * 1.7, y), (W / 2, y - r * 0.78), (W / 2 + r * 1.7, y), (W / 2, y + r * 0.78)], fill=c)
        for s in (-1, 1): x = W / 2 + s * 205; y = 74 + i * 164; d.polygon([(x - 34, y + 82), (x, y + 48), (x + 34, y + 82), (x, y + 116)], fill='#23506b')
    for x in range(48, W - 40, 22): d.line([(x, 600), (x, 632)], fill='#5e4a30', width=5)
    T.write(im, 'DOKUMA', (W / 2, 702), 118, '#23506b', max_width=W - 110); T.write(im, 'KİLİM · YÜN · İPEK', (W / 2, 794), 60, '#9c3a2b', max_width=W - 110); return T.art(im)


# ==================================================================================================== things that stand out from the wall
def edge(b, D, z, k, out=0.24):
    """Main cornice carried round the corner (z: upper edge of the one on the front), a hair lower so that the two never fight."""
    b.cornice(0, D, 0, z - 0.204, [(0, 0), (out * 0.9, 0.0), (out * 0.95, 0.03), (out * 0.95, 0.07), (out * 1.15, 0.11), (out * 1.2, 0.16), (0.05, 0.20)], k.trim, True, False)


def chimney(b, u, w, z0, zr, k, out=0.36, up=1.15):
    """Fireplace breast on stepped corbels that ends in a stone chimney above the roof zr."""
    b.box(u, u + w, -out, 0, z0, zr - 0.55, k.wall, 'btu')
    for j in range(3): t = 1 - (j + 1) / 3.6; b.prism([(0.01, z0 - 0.20 * j), (-out * (1 - j / 3), z0 - 0.20 * j), (-out * (1 - j / 3), z0 - 0.20 * j - 0.09), (-out * t * 0.98, z0 - 0.20 * (j + 1)), (0.01, z0 - 0.20 * (j + 1))], u + 0.05 * j, u + w - 0.05 * j, k.trim, 'x')
    c = u + w / 2; v = w * 0.30; zs = zr - 0.55; b.slab(u - 0.05, u + w + 0.05, -out - 0.05, 0.02, zs - 0.06, zs + 0.06, k.trim, 0.02)
    b.face([(u, -out, zs + 0.06), (u + w, -out, zs + 0.06), (c + v, -out + 0.10, zs + 0.55), (c - v, -out + 0.10, zs + 0.55)], k.smooth); b.face([(u, 0.0, zs + 0.06), (u, -out, zs + 0.06), (c - v, -out + 0.10, zs + 0.55), (c - v, 0.0, zs + 0.55)], k.smooth); b.face([(u + w, -out, zs + 0.06), (u + w, 0.0, zs + 0.06), (c + v, 0.0, zs + 0.55), (c + v, -out + 0.10, zs + 0.55)], k.smooth)
    y0, y1 = -out + 0.10, 0.30; b.box(c - v, c + v, y0, y1, zs + 0.55, zr + up - 0.35, k.wall, 'bu'); z = zr + up - 0.35; dk = BL.setdefault('hole', S.flat('hole', '#2a241d', 0.95, 0.2)); b.slab(c - v - 0.05, c + v + 0.05, y0 - 0.05, y1 + 0.05, z, z + 0.07, k.trim, 0.015); b.box(c - v, c + v, y0, y1, z + 0.07, z + 0.30, k.smooth, 'bu')
    for q in (-0.5, 0.5): b.face([(c + q * v - 0.07, y0 - 0.004, z + 0.09), (c + q * v + 0.07, y0 - 0.004, z + 0.09)] + [(x, y0 - 0.004, zz) for x, zz in arch_pts(c + q * v - 0.07, c + q * v + 0.07, z + 0.19, 0.07, 5)[::-1]], dk)
    b.slab(c - v - 0.07, c + v + 0.07, y0 - 0.07, y1 + 0.07, z + 0.30, z + 0.37, k.trim, 0.02, ''); b.prism([(c - v, z + 0.37), (c + v, z + 0.37), (c, z + 0.62)], y0 - 0.02, y1 + 0.02, k.trim)


def spout(b, u, z, k, out=0.62):
    """Stone water spout below the roof edge."""
    b.box(u - 0.10, u + 0.10, -out * 0.35, 0, z - 0.12, z - 0.03, k.trim, 'b'); b.box(u - 0.085, u + 0.085, -out, 0, z - 0.03, z + 0.03, k.trim, 'b')
    for s in (-1, 1): a = u + s * 0.085; b.box(min(a, a - s * 0.035), max(a, a - s * 0.035), -out, 0, z + 0.03, z + 0.11, k.trim, 'bu')


def downpipe(b, u, z0, z1, k):
    b.box(u - 0.09, u + 0.09, -0.20, -0.02, z1 - 0.20, z1, k.zinc, 'b'); b.tube([(u, -0.10, z1 - 0.2), (u, -0.075, z1 - 0.4), (u, -0.075, z0 + 0.25), (u, -0.20, z0 + 0.10)], 0.045, k.zinc, 6); n = max(2, int((z1 - z0) / 1.6))
    for i in range(n): z = z0 + 0.6 + (z1 - z0 - 1.2) * i / (n - 1); b.box(u - 0.06, u + 0.06, -0.13, 0, z, z + 0.035, k.iron, 'b')


def meter(b, u, z, k, zt=None):
    """Electric box with its conduit and a drooping cable."""
    m = BL.setdefault('meterbox', S.flat('meterbox', '#a9a594', 0.5, 0.30)); b.bevbox(u, u + 0.34, -0.15, 0, z, z + 0.46, m, 0.012); b.box(u + 0.05, u + 0.29, -0.156, -0.15, z + 0.22, z + 0.40, k.black, 'b'); b.box(u + 0.29, u + 0.31, -0.17, -0.15, z + 0.12, z + 0.18, k.iron, 'b')
    if zt: b.tube([(u + 0.10, -0.03, z + 0.46), (u + 0.10, -0.03, zt), (u + 0.02, -0.05, zt + 0.12)], 0.014, k.zinc, 4)


def niche(b, u, z, w, h, k, fn=pointed_arch, fill=None, d=0.16, ring=0.26, lamp=False):
    """Walled-up arch: moulded ring, sunk filling of rough blocks. → hole"""
    rise = w / 2 if fn is arch_pts else w * 0.62; p = fn(u, u + w, z + h - rise, rise, nseg(w)); b.face([(u, d, z), (u + w, d, z)] + [(x, d, zz) for x, zz in p[::-1]], fill or k.big); b.vouss(p, ring, 0, 0.028, k.trim, key=0.03); b.slab(u - 0.10, u + w + 0.10, -0.08, 0.02, z - 0.10, z, k.trim, 0.015); return (u, u + w, z, z + h, rise, fn, d)


def beams(b, u0, u1, z, k, n=6, out=0.26):
    for i in range(n): u = u0 + (u1 - u0) * i / max(1, n - 1); b.tube([(u, 0.05, z), (u, -out - 0.05 * (i % 2), z)], 0.065, k.pole, 7, caps=True)


def oriel(b, u, w, z, h, k, out=0.62, fn=pointed_arch, frame='star', lit=None):
    """Stone bay on corbels with a twin window, narrow side lights, a moulded lid: the outline of a rich Mardin house."""
    corbels(b, u + 0.18, u + w - 0.18, 0, z - 0.10, k, out * 0.98, 3, 0.66, 0.24); b.slab(u - 0.07, u + w + 0.07, -out - 0.07, 0.02, z - 0.10, z + 0.06, k.trim, 0.025, ''); q = twin(b, u + 0.30, z + 0.62, w - 0.60, h - 1.14, -out, k, fn, frame=frame, fw=0.12, hooded=False, sillout=0.10); b.awall(u, u + w, z + 0.06, z + h, -out, [q], k.wall, 0.17, k.smooth)
    for x, r in ((u, -90), (u + w, 90)):
        with b.at(x=x, y=0 if r < 0 else -out, rot=r): b.awall(0, out, z + 0.06, z + h, 0, [], k.wall)
    with b.at(x=u, y=0, rot=-90): lh = (0.17, 0.45, z + 0.80, z + 1.75); b.face([(lh[0], -0.004, lh[2]), (lh[1], -0.004, lh[2]), (lh[1], -0.004, lh[3]), (0.31, -0.004, lh[3] + 0.16), (lh[0], -0.004, lh[3])], k.glass, [(0, 0), (1, 0), (1, .9), (.5, 1), (0, .9)], 0.05); b.sweep([(lh[0], lh[2]), (lh[0], lh[3]), (0.31, lh[3] + 0.16), (lh[1], lh[3]), (lh[1], lh[2])], [(0, 0), (0, 0.03), (0.05, 0.03), (0.07, 0)], 0, k.trim)
    zc = z + h; b.cornice(u, u + w, -out, zc - 0.05, [(0, 0), (0.06, 0.02), (0.08, 0.08), (0.15, 0.12), (0.15, 0.19), (0.0, 0.21)], k.trim); b.face([(u - 0.13, -out - 0.13, zc + 0.15), (u + w + 0.13, -out - 0.13, zc + 0.15), (u + w - 0.25, 0.02, zc + 0.62), (u + 0.25, 0.02, zc + 0.62)], k.roof)
    b.face([(u - 0.13, 0.02, zc + 0.15), (u - 0.13, -out - 0.13, zc + 0.15), (u + 0.25, 0.02, zc + 0.62)], k.roof); b.face([(u + w + 0.13, -out - 0.13, zc + 0.15), (u + w + 0.13, 0.02, zc + 0.15), (u + w - 0.25, 0.02, zc + 0.62)], k.roof)


def wash_line(b, u0, u1, z, k, seed=0, out=0.62):
    """Washing on a line between two iron brackets in front of the wall."""
    for u in (u0, u1): b.tube([(u, 0.02, z), (u, -out - 0.06, z)], 0.014, k.iron, 4); b.tube([(u, 0.0, z - 0.34), (u, -out * 0.72, z)], 0.010, k.iron, 3)
    laundry(b, (u0, -out, z), (u1, -out, z), k, seed)


def arm_sign(b, x, y, z, w, h, text, k, bg='#7c3020', color='#f3e3bd', icon=None):
    """Shop sign at right angles to the front (in the frame of the model): board on an iron arm, readable for whoever comes down the street."""
    b.tube([(x, y, z + 0.10), (x, y - w - 0.18, z + 0.10)], 0.016, k.iron, 5); b.tube([(x, y, z + 0.42), (x, y - w * 0.55, z + 0.34), (x, y - w - 0.10, z + 0.11)], 0.010, k.iron, 4); b.blob(x, y - w - 0.20, z + 0.10, 0.032, 0.032, 0.032, k.brass, 1, 0, 6, 5)
    for q in (0.18, 0.86): b.tube([(x, y - 0.10 - w * q, z + 0.10), (x, y - 0.10 - w * q, z)], 0.006, k.iron, 3)
    with b.at(x=x - 0.028, y=y - 0.10, rot=-90): b.box(0, w, 0, 0.056, z - h, z, k.beam, 'f' if False else ''); letters(b, 0.02, w - 0.02, z - h + 0.02, z - 0.02, -0.004, text, k, 0.62, color, bg, frame=False, name='arm_' + ''.join(c for c in text.lower() if c.isalnum() and c.isascii()))


# ==================================================================================================== riding surface
def tooled(name, seed=0, course=0.42, size=0.78, pal=PALE):
    """Steep stone slabs for wheels and feet: uv in metres (u along the ride, v across), staggered joints, bush-hammered lines across the slope,
    a pale polished track in the middle, moss and dust along the edges."""
    P = np.array([lin(x) for x in pal]); avg = P.mean(0)

    def f(q):
        s = seed * 47 + 5; u, v = q.uv[:, 0], q.uv[:, 1]; w = (q.fbm(1.6, 3, 0.6, s + 3) - 0.5) * 0.03; n = q.fbm(5, 5, 0.62, s + 1); fine = q.fbm(46, 3, 0.6, s + 2); d, r, (fx, fy), row = courses(v + w + 40, u + w, size, course, 0.014, 0.55, None, s); d = d + (n - 0.55) * 0.014; m = step(d, -0.002, 0.007); r2 = rand((r * 99991).astype(int), seed=s)
        c = sc(P[(r * len(P) * 0.9999).astype(int)], (0.82 + 0.30 * r2) * (0.82 + 0.34 * n) * (0.95 + 0.1 * fine)); ln = 0.5 + 0.5 * np.sin((u + 0.012 * n) * 2 * math.pi / 0.040); chis = step(ln, 0.45, 0.10) * step(d, 0.012, 0.030) * step(n + 0.25 * r2, 0.40, 0.55); tr = np.exp(-((v + 0.05) / 0.52) ** 2) * (0.55 + 0.45 * step(n, 0.35, 0.6)); c = sc(c, 1 - 0.19 * chis * (1 - 0.65 * tr)); c = mix(c, C('#ece1c8') * 0.96, tr * 0.34)
        c = mix(c, sc(C('#8b7755'), 0.55 + 0.6 * n), (1 - m) * 0.92); e = step(np.abs(v), 0.90, 1.22); c = mix(c, sc(C('#9a875f'), 0.7 + 0.6 * n), e * step(n, 0.42, 0.62) * 0.65); mo = step(q.fbm(3.1, 4, 0.62, s + 6), 0.60, 0.72) * np.maximum(e, 0.35 * (1 - m)); c = mix(c, sc(C('#7c8150'), 0.7 + 0.5 * fine), mo * 0.55); sk = step(np.abs(v + 0.10 + 0.05 * np.sin(u * 2.1)), 0.030, 0.012) * step(q.fbm((2, 2, 2), 3, 0.6, s + 8), 0.50, 0.62); c = sc(c, 1 - 0.20 * sk)
        lip = 1 - step(d, 0.006, 0.026); c = sc(c, 1 + 0.12 * lip * m); return dict(c=c, h=m * 0.008 + step(d, 0, 0.04) * 0.005 - chis * 0.003 + n * 0.005 + fine * 0.001, paint=0.5, rough=0.86 - 0.12 * tr)
    return Mat(name, f, avg=avg * 0.9, rough=0.88, spec=0.24)
