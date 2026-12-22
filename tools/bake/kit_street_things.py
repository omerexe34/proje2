"""Street furniture of the street kit. Every function returns a B: centre at the origin, standing on z = 0, front to −y, length along x.
extras kind: 'prop' stands on the street, 'wall' hangs on a wall in the plane y = 0 (origin where it is fixed), 'hang' hangs between houses
(origin in the middle between the two fixing points, cloth and cables below z = 0)."""
import math
import numpy as np
import kit_street_parts as P
from kit_street_parts import C, Mat, mix, sc, sat, beam, rbox, rrect, rpoly, turn, skin, sweep, spline, spheroid, rope, step, rand, canvas, write, glyph
from shape import B
import surf as S
from noise import cells

TAU = 2 * math.pi


class Set:
    """Materials that several things share (made anew for every picture, because day and night differ)."""
    def __init__(s):
        s.iron = castiron('iron_green', '#1f3a33'); s.black = castiron('iron_black', '#26282b'); s.brass = P.shine('brass', '#a8792c', 0.22, 6.0, 0.4); s.steel = P.shine('steel', '#6a6e72', 0.32, 6.0, 0.5, rust=0.2); s.zinc = S.metal('zinc', '#9aa0a3', 0.10, 5, gloss=0.42, bare=True)
        s.oak = P.timber('oak', '#a9794c', 0.30, 1); s.old = P.timber('oldwood', '#8f7252', 0.65, 2); s.walnut = P.timber('walnut', '#6b4226', 0.12, 3, rough=0.5); s.bent = P.timber('bentwood', '#7a4524', 0.05, 4, rough=0.36, knots=0.0); s.crate = P.timber('cratewood', '#c79f68', 0.30, 5, knots=1.0); s.rush = P.rush()
        s.lampg = P.lampglass('lampglass', '#ffd49a', 6.0); s.tea = P.plain('tea', '#a5340c', 0.06, 0.6, 1.0, vary=0.05, dirt=0.1); s.glass = P.plain('glassrim', '#dfe7e4', 0.06, 0.8, 1.0, vary=0.04, dirt=0.1); s.china = P.plain('china', '#f3efe6', 0.15, 0.6, 0.8, vary=0.04, dirt=0.3); s.red = P.plain('redpaint', '#b3261e', 0.35, 0.5, 0.5); s.cream = P.plain('creampaint', '#efe3c8', 0.4, 0.5, 0.4)
        s.white = P.plain('whiteplastic', '#ecebe5', 0.45, 0.4, 0.2); s.dark = P.plain('darkplastic', '#22252a', 0.5, 0.4); s.terra = P.plain('terracotta', '#b8643c', 0.85, 0.25, vary=0.22, dirt=0.6, grain=0.15); s.rope = P.plain('rope', '#b79a6a', 0.9, 0.1, grain=0.5)


def castiron(name, color, flutes=0, v0=0.0, v1=0.0):
    """Painted cast iron: thick old paint, bare metal shine on edges, a little rust in the corners. flutes: grooves of a turned shaft between
    v0 and v1 metres along the profile."""
    base = C(color)

    def f(q):
        n = q.fbm(6, 4, 0.62, 3); fi = q.fbm(70, 3, 0.6, 4); c = sc(np.broadcast_to(base, (q.n, 3)), 0.80 + 0.4 * n); h = fi * 0.0008 + n * 0.0012
        if flutes: a = np.cos(q.uv[:, 0] * TAU * flutes); k = step(q.uv[:, 1], v0, v0 + 0.04) * step(q.uv[:, 1], v1, v1 - 0.04); h = h + 0.0045 * a * k; c = sc(c, 1 - 0.35 * k * step(a, 0.2, -0.9))
        t = n * 0.6 + fi * 0.2 + q.ao * 0.20; k = step(t, 0.62, 0.70); c = mix(c, C('#6b3a1e') * 0.8, k * 0.7); c = mix(c, C('#8b8f8a') * 0.7, q.edge * 0.35 * step(fi, 0.35, 0.7)); d = step(q.NG[:, 2], 0.5, 0.95) * 0.30 + step(q.z, 0.5, 0.0) * 0.25 * n; c = mix(c, C('#8a7c66'), d); return dict(c=c, h=h, paint=0.0, rough=np.clip(0.36 + 0.4 * k + 0.4 * d, 0, 0.95))
    return Mat(name, f, avg=base * 1.1, rough=0.36, spec=0.55)


def marble(name='marble', color='#ece9e2', vein='#7d7a78'):
    a, v = C(color), C(vein)
    def f(q): w = np.column_stack([q.fbm(3, 4, 0.6, 1), q.fbm(3, 4, 0.6, 2), q.fbm(3, 4, 0.6, 3)]) - .5; r = 1 - np.abs(q.fbm(2.6, 4, 0.55, 5, P=(q.P + 0.25 * w).astype(np.float32)) - .5) * 2; k = step(r, 0.90, 0.995) * 0.55 + step(q.fbm(1.7, 3, 0.6, 7), 0.45, 0.8) * 0.15; return dict(c=mix(sc(np.broadcast_to(a, (q.n, 3)), 0.94 + 0.08 * q.fbm(9, 3, 0.6, 9)), v, k), h=np.zeros(q.n, np.float32), paint=0.0, rough=0.16)
    return Mat(name, f, avg=a * 0.9, rough=0.16, spec=0.6, coat=0.5)


# ---------------------------------------------------------------------------------------------------- small parts used again and again
def tea(b, x, y, z, s, full=0.8):
    """Tulip glass of tea on its saucer."""
    with b.at(x=x, y=y, z=z): turn(b, [(0.024, 0.0), (0.050, 0.007), (0.052, 0.010), (0.028, 0.006), (0, 0.006)], s.china, 9); turn(b, [(0.021, 0.008), (0.022, 0.016), (0.0165, 0.045), (0.0225, 0.045 + 0.030 * full), (0.027, 0.092, s.glass), (0.024, 0.092, s.glass), (0.021, 0.045 + 0.030 * full, s.glass), (0, 0.045 + 0.030 * full)], s.tea, 8)


def chair(b, s, wood=None, seat=None, h=0.45, w=0.40, top=0.88):
    """Tea-house chair with a rush seat; the sitter looks to +x."""
    m = wood or s.bent; r = 0.0165; d = 0.40; x0, x1 = -d / 2, d / 2; y = w / 2
    for sy in (-1, 1):
        b.tube([(x1 + 0.015, sy * (y + 0.005), 0), (x1 - 0.005, sy * (y - 0.015), h + 0.005)], [r * 0.75, r * 1.1], m, 7, caps=True); b.tube([(x0 - 0.055, sy * (y + 0.005), 0), (x0 + 0.005, sy * (y - 0.015), h * 0.55), (x0 + 0.005, sy * (y - 0.018), h + 0.06), (x0 - 0.045, sy * (y - 0.02), top - 0.12), (x0 - 0.075, sy * (y - 0.022), top)], [r * 0.8, r * 1.1, r * 1.15, r, r * 0.75], m, 7, caps=True)
        for z in (0.14, 0.27): b.tube([(x0 - 0.02, sy * (y - 0.002), z), (x1 + 0.005, sy * (y - 0.005), z)], 0.010, m, 5)
        rbox(b, x0, x1, sy * (y - 0.015) - 0.014, sy * (y - 0.015) + 0.014, h - 0.035, h + 0.010, m, 0.006)
    for x, z in ((x1 + 0.003, 0.22), (x0 - 0.025, 0.20)): b.tube([(x, -y, z), (x, y, z)], 0.010, m, 5)
    for x in (x0, x1): rbox(b, x - 0.014, x + 0.014, -y + 0.015, y - 0.015, h - 0.035, h + 0.010, m, 0.006, '', 'y')
    b.sheet(lambda u, v: (x0 + 0.008 + (d - 0.016) * u, -y + 0.022 + (w - 0.044) * v, h + 0.012 - 0.020 * (1 - abs(2 * u - 1) ** 2) * (1 - abs(2 * v - 1) ** 2)), 4, 4, seat or s.rush); b.quad((x0, y - .03, h - 0.03), (x1, y - .03, h - 0.03), (x1, -y + .03, h - 0.03), (x0, -y + .03, h - 0.03), seat or s.rush)
    for z, hh in ((0.62, 0.045), (0.72, 0.045), (top - 0.055, 0.075)):
        bx = x0 + 0.005 - (z - h - 0.06) * 0.17; pa = [(bx - 0.030 * (1 - (2 * t - 1) ** 2), -y + 0.02 + (w - 0.04) * t, z) for t in np.linspace(0, 1, 6)]; sweep(b, pa, [(-0.007, -hh / 2), (0.007, -hh / 2), (0.007, hh / 2), (-0.007, hh / 2)], m)


def stool(b, s, h=0.30, w=0.32, wood=None):
    """Low wooden stool with a rush seat."""
    m = wood or s.oak; y = w / 2
    for sx in (-1, 1):
        for sy in (-1, 1): b.tube([(sx * (y + 0.012), sy * (y + 0.012), 0), (sx * (y - 0.012), sy * (y - 0.012), h + 0.022)], [0.014, 0.018], m, 7, caps=True)
        b.tube([(sx * y, -y, 0.11), (sx * y, y, 0.11)], 0.010, m, 5); b.tube([(-y, sx * y, 0.15), (y, sx * y, 0.15)], 0.010, m, 5); rbox(b, sx * (y - 0.012) - 0.012, sx * (y - 0.012) + 0.012, -y + 0.02, y - 0.02, h - 0.030, h + 0.012, s.rush, 0.010, '', 'y'); rbox(b, -y + 0.02, y - 0.02, sx * (y - 0.012) - 0.012, sx * (y - 0.012) + 0.012, h - 0.030, h + 0.012, s.rush, 0.010)
    b.sheet(lambda u, v: (-y + w * u, -y + w * v, h + 0.014 - 0.018 * (1 - abs(2 * u - 1) ** 2) * (1 - abs(2 * v - 1) ** 2)), 4, 4, s.rush)


def lantern(b, x, y, z, s, m, k=1.0, n=6, power=2.5, top_hook=False):
    """Old street lantern: glass panes between iron bars, a pointed roof with a chimney and a finial. (x, y, z): foot of the lantern."""
    with b.at(x=x, y=y, z=z, scale=k):
        turn(b, [(0.0, -0.05), (0.022, -0.045), (0.030, -0.01), (0.060, 0.010), (0.092, 0.020), (0.092, 0.034), (0.080, 0.036)], m, n, sharp=True); turn(b, [(0.080, 0.036), (0.132, 0.330)], s.lampg, n, smooth=False); a = np.arange(n) * TAU / n
        for t in a: beam(b, (0.083 * math.cos(t), 0.083 * math.sin(t), 0.030), (0.136 * math.cos(t), 0.136 * math.sin(t), 0.335), 0.012, 0.012, m, (math.cos(t), math.sin(t), 0), 0.003)
        turn(b, [(0.136, 0.322), (0.152, 0.328), (0.152, 0.344), (0.140, 0.350), (0.085, 0.402), (0.062, 0.410), (0.062, 0.445), (0.078, 0.450), (0.040, 0.485), (0.014, 0.495), (0.012, 0.515), (0.024, 0.530), (0.012, 0.548), (0, 0.575)], m, n, sharp=False)
        for t in a: c, q = math.cos(t), math.sin(t); b.tube([(0.150 * c, 0.150 * q, 0.340), (0.158 * c, 0.158 * q, 0.365), (0.150 * c, 0.150 * q, 0.375)], 0.006, m, 4, caps=True)
        if P.night(): b.light(0, 0, 0.19, '#ffd9a4', power, 0.07)


def scroll(b, path, r0, r1, m, turns=1.25, side=1, ax=(1, 0), rad=0.09, n=16, nn=5):
    """Wrought scroll: a bar along `path` (points (a, z) in the plane of the direction ax) that ends in a spiral."""
    pt = lambda a, z: (ax[0] * a, ax[1] * a, z); P0 = [np.array(p, float) for p in path]; e = P0[-1]; d = e - P0[-2]; d /= np.linalg.norm(d); nrm = np.array([-d[1], d[0]]) * side; c = e + nrm * rad; a0 = math.atan2(*(e - c)[::-1]); out = [pt(*p) for p in P0]
    for i in range(1, n + 1): t = i / n; r = rad * (1 - 0.80 * t); a = a0 + side * TAU * turns * t; out.append(pt(c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    b.tube(out, list(np.linspace(r0, r1, len(out))), m, nn, caps=True)


# ---------------------------------------------------------------------------------------------------- lamps
def lamp_double(name='lamp_double', seed=31):
    """Old double-armed lamp post, 4.35 m."""
    b = B(name, seed); s = Set(); m = s.iron; fl = castiron('iron_fluted', '#1f3a33', 12, 0.95, 2.95); st = S.stone('kerbstone', 'smooth', ('#a8a196', '#8d867b'), seed=4)
    turn(b, [(0.30, 0.0), (0.30, 0.07), (0.275, 0.095), (0.0, 0.095)], st, 8, 22.5, 382.5, smooth=False, sharp=True)
    turn(b, [(0.225, 0.095), (0.225, 0.145), (0.205, 0.165), (0.190, 0.18), (0.185, 0.23), (0.165, 0.26), (0.150, 0.28), (0.150, 0.66), (0.168, 0.68), (0.176, 0.71), (0.168, 0.74), (0.130, 0.77)], m, 8, 22.5, 382.5, smooth=False, sharp=True)
    for i in range(8):                                                         # sunk panels in the octagonal foot
        a = math.radians(45 * i); ap = 0.150 * math.cos(math.pi / 8)
        if math.sin(a) < 0.5:
            with b.at(rot=math.degrees(a) + 90, x=ap * math.cos(a), y=ap * math.sin(a)): b.box(-0.032, 0.032, -0.012, 0.002, 0.31, 0.63, m, 'b'); b.lathe([(0.018, 0), (0.012, 0.006), (0, 0.008)], m, 8) if False else None
    turn(b, [(0.128, 0.77), (0.105, 0.83), (0.088, 0.95), (0.098, 0.98), (0.104, 1.00), (0.098, 1.02), (0.078, 1.05), (0.070, 1.10), (0.052, 2.78), (0.060, 2.80), (0.074, 2.83), (0.074, 2.87), (0.056, 2.90), (0.050, 2.96), (0.066, 3.02), (0.078, 3.10), (0.060, 3.18), (0.040, 3.24), (0.034, 3.62), (0.050, 3.65), (0.050, 3.68), (0.028, 3.72), (0.040, 3.78), (0.030, 3.85), (0.010, 3.93), (0.0, 4.02)], fl, 14)
    for i in range(8): a = TAU * i / 8 + 0.2; c, q = math.cos(a), math.sin(a); skin(b, [[(c * r - q * w, q * r + c * w, z) for w in (-ww, 0, ww)] for r, z, ww in ((0.062, 2.96, 0.022), (0.090, 3.04, 0.030), (0.118, 3.09, 0.020), (0.128, 3.075, 0.006))], m)   # leaf collar
    for sx in (-1, 1):
        A = spline([(0.03, 3.13), (0.20, 3.08), (0.40, 3.16), (0.56, 3.33), (0.62, 3.50)], 4); b.tube([(sx * a, 0, z) for a, z in A], [0.026 - 0.010 * i / (len(A) - 1) for i in range(len(A))], m, 7); scroll(b, spline([(0.45, 3.205), (0.36, 3.24), (0.26, 3.33)], 3), 0.013, 0.007, m, 1.3, 1 if sx > 0 else 1, (sx, 0), 0.075); scroll(b, spline([(0.14, 3.09), (0.19, 3.00), (0.28, 2.95)], 3), 0.012, 0.006, m, 1.2, 1, (sx, 0), 0.055); scroll(b, spline([(0.50, 3.25), (0.57, 3.24), (0.63, 3.29)], 3), 0.010, 0.006, m, 1.1, 1, (sx, 0), 0.038, 12)
        turn_at(b, sx * 0.62, 0, 3.46, [(0.016, 0.0), (0.040, 0.03), (0.046, 0.05), (0.022, 0.07), (0.018, 0.10)], m, 8); lantern(b, sx * 0.62, 0, 3.60, s, m, 1.12, power=3.0)
    b.extras = dict(kind='prop', lamp=[[-0.62, 0, 3.81], [0.62, 0, 3.81]]); return b


def turn_at(b, x, y, z, prof, mat, n=8):
    with b.at(x=x, y=y, z=z): turn(b, prof, mat, n)


def lamp_wall(name='lamp_wall', seed=32):
    """Wall lamp on a wrought bracket; fixed at the origin, reaches 0.75 m into the street."""
    b = B(name, seed); s = Set(); m = s.black; q = rpoly([(-0.05, -0.24), (0, -0.29), (0.05, -0.24), (0.05, 0.20), (0, 0.26), (-0.05, 0.20)], 0.012, 2); b.prism([tuple(p) for p in q], -0.014, 0.0, m, caps='near')
    for z in (-0.19, 0.16): turn_at(b, 0, -0.014, z, [(0.012, 0)], m) if False else None; rbox(b, -0.012, 0.012, -0.026, -0.012, z - 0.012, z + 0.012, m, 0.004, 'b')
    ax = (0, -1); A = spline([(0.0, 0.12), (0.22, 0.16), (0.46, 0.12), (0.60, 0.17), (0.66, 0.115)], 4); b.tube([(0, -a, z) for a, z in A], 0.013, m, 6); D = spline([(0.0, -0.20), (0.14, -0.16), (0.26, -0.02), (0.36, 0.125)], 4); b.tube([(0, -a, z) for a, z in D], 0.011, m, 6); scroll(b, spline([(0.10, -0.175), (0.18, -0.20), (0.24, -0.16)], 3), 0.009, 0.005, m, 1.2, 1, ax, 0.05, 14); scroll(b, spline([(0.03, 0.10), (0.07, 0.02), (0.13, -0.02)], 3), 0.009, 0.005, m, 1.2, 1, ax, 0.042, 14)
    b.tube([(0, -0.66, 0.12), (0, -0.66, 0.045)], 0.007, m, 5); lantern(b, 0, -0.66, -0.52, s, m, 0.98, power=1.6); b.extras = dict(kind='wall', lamp=[[0, -0.66, -0.33]]); return b


def lamp_modern(name='lamp_modern', seed=33):
    """Modern steel mast, 6 m, with a flat LED head and a cloth banner of the race."""
    b = B(name, seed); s = Set(); g = P.plain('mastpaint', '#4a5054', 0.42, 0.6, 0.2, vary=0.06, dirt=0.4); b.box(-0.16, 0.16, -0.16, 0.16, 0.0, 0.016, s.zinc, 'u')
    for x in (-0.12, 0.12):
        for y in (-0.12, 0.12): turn_at(b, x, y, 0.016, [(0.017, 0), (0.017, 0.018), (0.009, 0.018), (0.009, 0.040), (0, 0.040)], s.zinc, 6)
    H = [0.016, 0.05, 1.4, 2.9, 4.2, 5.35]; turn(b, [(0.092, 0.016), (0.092, 0.05), (0.084, 0.055)] + [(0.084 - 0.036 * (h / 5.6), h) for h in H[2:]], g, 14); A = spline([(0, 5.35), (0.02, 5.62), (0.16, 5.86), (0.42, 5.97), (0.72, 6.0)], 4); b.tube([(a, 0, z) for a, z in A], [0.048 - 0.014 * i / (len(A) - 1) for i in range(len(A))], g, 12)
    rbox(b, 0.66, 1.34, -0.115, 0.115, 5.965, 6.03, g, 0.022); q = P.lampglass('ledpanel', '#fff1d8', 9.0, '#f3f3ee'); b.quad((0.72, 0.09, 5.9635), (1.30, 0.09, 5.9635), (1.30, -0.09, 5.9635), (0.72, -0.09, 5.9635), q)
    for i in range(5): rbox(b, 0.76 + 0.11 * i, 0.775 + 0.11 * i, -0.085, 0.085, 6.028, 6.052, g, 0.004, 'u', 'y')
    if P.night(): b.light(1.0, 0, 5.93, '#fff0d6', 7.0, 0.12)
    rbox(b, -0.040, 0.040, -0.097, -0.070, 0.45, 0.85, g, 0.010, 'b'); b.box(-0.008, 0.008, -0.099, -0.096, 0.63, 0.66, s.dark, 'b')
    im = canvas(300, 900, '#e9e4d8'); d = P_draw(im); d.polygon([(0, 0), (300, 0), (300, 250), (0, 420)], fill='#c4361f'); d.polygon([(0, 640), (300, 470), (300, 900), (0, 900)], fill='#1d5a72'); d.polygon([(0, 420), (300, 250), (300, 285), (0, 455)], fill='#e6a42c'); write(im, 'DİK', (150, 92), 130, '#fff6e2', 'BarlowCondensed-800i', spacing=2); write(im, 'İNİŞ', (150, 204), 130, '#fff6e2', 'BarlowCondensed-800i', spacing=2); glyph(im, 'bike', (52, 395, 248, 545), '#23252b', 13); write(im, 'ŞEHİR', (150, 690), 96, '#fff6e2', 'BarlowCondensed-700', spacing=4); write(im, 'KUPASI', (150, 785), 96, '#fff6e2', 'BarlowCondensed-700', spacing=4)
    ban = P.printed('mastbanner', im, 0.15, 0.85); ban.soft = 0.35
    for z in (2.62, 4.30): b.tube([(-0.05, 0, z), (-0.68, 0, z)], 0.013, s.zinc, 6, caps=True); turn_at(b, 0, 0, z - 0.02, [(0.085, 0), (0.085, 0.04)], s.zinc, 12)
    with b.moving(wind=lambda p: 0.25 * max(0.0, (-p[0] - 0.08) / 0.6)): b.sheet(lambda u, v: (-0.66 + 0.57 * u, 0.018 * math.sin(v * 7 + u * 3) * (1 - abs(2 * v - 1)), 2.62 + 1.68 * v), 3, 7, ban, True)
    im = canvas(200, 200, (0, 0, 0, 0)); st = canvas(200, 200, '#e6a42c'); write(st, 'YOKUŞ', (100, 70), 60, '#23252b', max_width=180); write(st, 'AŞAĞI', (100, 132), 60, '#23252b', max_width=180); sk = P.printed('sticker_a', st, 0.4, 0.5); turn_strip(b, 0.0835, 1.35, 1.45, -115, -55, sk); b.extras = dict(kind='prop', lamp=[[1.0, 0, 5.95]]); return b


def P_draw(im):
    from PIL import ImageDraw
    return ImageDraw.Draw(im)


def turn_strip(b, r, z0, z1, a0, a1, m, n=4):
    """Picture glued around a post."""
    k = np.radians(np.linspace(a0, a1, n + 1)); sid = b._sid()
    for i in range(n): b.face([(r * math.cos(k[i]), r * math.sin(k[i]), z0), (r * math.cos(k[i + 1]), r * math.sin(k[i + 1]), z0), (r * math.cos(k[i + 1]), r * math.sin(k[i + 1]), z1), (r * math.cos(k[i]), r * math.sin(k[i]), z1)], m, [(i / n, 0), ((i + 1) / n, 0), ((i + 1) / n, 1), (i / n, 1)], 0.5, False, sid)


# ---------------------------------------------------------------------------------------------------- benches
def bench_iron(name='bench_iron', seed=34):
    """Park bench with cast-iron scroll ends, 1.75 m."""
    b = B(name, seed); s = Set(); w = P.timber('benchslat', '#8a5a33', 0.35, 6, 0.0, '#4a6b4c', 0.75, rough=0.6); bar = [(-0.020, -0.007), (0.020, -0.007), (0.020, 0.007), (-0.020, 0.007)]
    for x in (-0.72, 0.72):
        pt = lambda L: [(x, y, z) for y, z in L]
        for L in (spline([(-0.30, 0.0), (-0.27, 0.12), (-0.24, 0.28), (-0.27, 0.42), (-0.10, 0.42), (0.14, 0.395), (0.21, 0.52), (0.27, 0.70), (0.33, 0.88)], 2), spline([(0.30, 0.0), (0.24, 0.12), (0.13, 0.28), (0.15, 0.395)], 3), spline([(-0.25, 0.43), (-0.29, 0.55), (-0.25, 0.64), (-0.12, 0.655), (0.05, 0.63), (0.235, 0.64)], 3), spline([(-0.265, 0.12), (-0.10, 0.20), (0.05, 0.20), (0.22, 0.12)], 3)): sweep(b, pt(L), bar, s.black, up=(1, 0, 0), caps=True)
        with b.at(x=x): scroll(b, spline([(-0.18, 0.41), (-0.10, 0.33), (0.02, 0.29)], 3), 0.009, 0.006, s.black, 1.1, -1, (0, 1), 0.045, 12)
        for y in (-0.30, 0.30): rbox(b, x - 0.035, x + 0.035, y - 0.05, y + 0.05, 0.0, 0.018, s.black, 0.005, 'u')
    for i, (y, z) in enumerate([(-0.275, 0.428), (-0.205, 0.446), (-0.135, 0.448), (-0.065, 0.441), (0.005, 0.430), (0.075, 0.420)]): t = [12, 2, -5, -8, -9, -8][i]; slat(b, y, z, -t, w)
    for y, z, t in ((0.178, 0.50, 68), (0.205, 0.575, 70), (0.230, 0.65, 71), (0.256, 0.725, 72), (0.282, 0.80, 72), (0.306, 0.872, 72)): slat(b, y - 0.022, z, t, w)
    b.extras = dict(kind='prop'); return b


def slat(b, y, z, tilt, m, L=1.75, w=0.056, t=0.026):
    with b.at(y=y, z=z, rx=tilt, x=float(b.r.uniform(-.004, .004))):
        rbox(b, -L / 2, L / 2, -w / 2, w / 2, -t / 2, t / 2, m, 0.006, '', 'x')


def bench_blue(name='bench_blue', seed=35):
    """Painted timber bench from the front of a house, 1.6 m, with two cushions, a glass of tea and a newspaper. The paint can be tinted."""
    b = B(name, seed); s = Set(); w = P.timber('bluebench', '#9a7a55', 0.4, 7, 1.0, '#efeae0', 0.62, rough=0.6)
    for x in (-0.70, 0.70):
        beam(b, (x, -0.23, 0), (x, -0.23, 0.62), 0.055, 0.055, w, (0, 1, 0)); beam(b, (x, 0.22, 0), (x, 0.20, 0.42), 0.055, 0.055, w, (0, 1, 0)); beam(b, (x, 0.20, 0.42), (x, 0.31, 0.92), 0.055, 0.05, w, (0, 1, 0)); beam(b, (x, -0.24, 0.37), (x, 0.22, 0.37), 0.035, 0.075, w); beam(b, (x, -0.22, 0.13), (x, 0.21, 0.13), 0.03, 0.05, w); rbox(b, x - 0.045, x + 0.045, -0.28, 0.26, 0.615, 0.642, w, 0.010, '', 'y')
    beam(b, (-0.70, 0.0, 0.13), (0.70, 0.0, 0.13), 0.03, 0.05, w); rbox(b, -0.72, 0.72, -0.255, -0.228, 0.335, 0.405, w, 0.006)
    for i in range(4): rbox(b, -0.80, 0.80, -0.275 + i * 0.122, -0.275 + i * 0.122 + 0.114, 0.408, 0.432, w, 0.006)
    for z, h in ((0.545, 0.085), (0.68, 0.085), (0.835, 0.12)): y = 0.205 + (z - 0.42) * 0.22 - 0.045; beam(b, (-0.80, y, z), (0.80, y, z), 0.024, h, w, (0, 0.22, 1))
    c1, c2 = P.cloth('cushion_a', '#b5402e', '#ead9b4', 'floral', 6, soft=0), P.cloth('cushion_b', '#d9a13a', '#8a3a2a', 'stripe', 7, soft=0); cushion(b, -0.44, -0.02, 0.432, 0.46, 0.42, 0.075, c1); cushion(b, 0.05, -0.02, 0.432, 0.44, 0.42, 0.07, c2)
    with b.at(x=0.02, y=0.175, z=0.685, rx=72): cushion(b, 0, 0, 0, 0.42, 0.36, 0.09, c1)
    tea(b, 0.42, -0.10, 0.432, s); newspaper(b, 0.62, 0.03, 0.434, 20); b.extras = dict(kind='prop'); return b


def cushion(b, x, y, z, w, d, h, m, n=5):
    f = lambda u, v, k: (x - w / 2 + w * u, y - d / 2 + d * v, z + h / 2 + k * h / 2 * (max(0.0, 1 - abs(2 * u - 1) ** 3.0) * max(0.0, 1 - abs(2 * v - 1) ** 3.0)) ** 0.45); b.sheet(lambda u, v: f(u, v, 1), n, n, m); b.sheet(lambda u, v: f(u, 1 - v, -0.9), n, 2, m)


def newspaper(b, x, y, z, rot, w=0.20, d=0.28):
    im = canvas(320, 440, '#e9e5da'); D = P_draw(im); write(im, 'YOKUŞ POSTASI', (160, 34), 50, '#1c1d20', max_width=300); D.line([(12, 62), (308, 62)], fill='#1c1d20', width=3); write(im, 'BİSİKLETÇİLER ŞEHİRDE', (160, 86), 32, '#1c1d20', max_width=296); D.rectangle([14, 110, 200, 236], fill='#8f8b82'); glyph(im, 'bike', (50, 122, 164, 228), '#2b2c30', 7)
    for c, x0 in enumerate((14, 112, 212)):
        for i in range(22): yy = 252 + i * 8 if c < 2 else 112 + i * 14; D.line([(x0, yy), (x0 + (90 if i % 6 != 5 else 50), yy)], fill='#77746d', width=3)
    m = P.printed('newspaper', im, 0.2, 0.8)
    with b.at(x=x, y=y, z=z, rot=rot): b.sheet(lambda u, v: (-w / 2 + w * u, -d / 2 + d * v, 0.006 + 0.010 * math.sin(u * 3 + v * 2)), 3, 3, m); b.sheet(lambda u, v: (-w / 2 + 0.012 + w * u, -d / 2 + 0.008 + d * v, 0.001), 1, 1, m)


# ---------------------------------------------------------------------------------------------------- tea garden
def cafe_table(b, s, r=0.33, h=0.72):
    turn(b, [(r - 0.012, h - 0.030), (r, h - 0.026, s.brass), (r, h - 0.006, s.brass), (r - 0.006, h, s.brass), (0, h)], marble(), 24); turn(b, [(0.045, 0.10), (0.050, 0.13), (0.030, 0.17), (0.024, 0.30), (0.036, 0.36), (0.036, 0.39), (0.022, 0.44), (0.020, 0.62), (0.040, 0.66), (0.11, h - 0.028)], s.black, 10)
    for i in range(3): a = TAU * i / 3 + 0.35; c, q = math.cos(a), math.sin(a); L = spline([(0.03, 0.20), (0.11, 0.17), (0.20, 0.07), (0.27, 0.018)], 3); sweep(b, [(c * r_, q * r_, z) for r_, z in L], [(-0.014, -0.010), (0.014, -0.010), (0.008, 0.012), (-0.008, 0.012)], s.black, caps=True); turn_at(b, c * 0.27, q * 0.27, 0.0, [(0.026, 0), (0.028, 0.012), (0.016, 0.022), (0, 0.024)], s.black, 8)


def cafe_set(name='cafe_set', seed=36):
    """Round marble table with two chairs, tea, sugar, a small vase and a newspaper."""
    b = B(name, seed); s = Set(); cafe_table(b, s)
    with b.at(x=-0.62, y=-0.04, rot=8): chair(b, s)
    with b.at(x=0.60, y=0.10, rot=196): chair(b, s)
    tea(b, -0.17, -0.10, 0.72, s); tea(b, 0.18, 0.02, 0.72, s, 0.5); turn_at(b, 0.0, -0.17, 0.72, [(0.024, 0), (0.040, 0.012), (0.043, 0.034), (0.038, 0.034), (0.034, 0.020), (0, 0.018)], s.china, 9)
    for i in range(5): rbox(b, -0.018 + 0.011 * i, -0.008 + 0.011 * i, -0.19 + 0.013 * (i % 3), -0.18 + 0.013 * (i % 3), 0.742 + 0.004 * (i % 2), 0.752 + 0.004 * (i % 2), s.china, 0.001)
    vase(b, 0.02, 0.10, 0.72, s); newspaper(b, 0.14, -0.19, 0.721, -35, 0.15, 0.21); b.extras = dict(kind='prop'); return b


def vase(b, x, y, z, s):
    turn_at(b, x, y, z, [(0.018, 0), (0.030, 0.02), (0.030, 0.05), (0.013, 0.085), (0.017, 0.10), (0.012, 0.10), (0, 0.09)], P.plain('vaseblue', '#2f6f9f', 0.12, 0.6, 1.0), 9); lf = S.leaf('stem', '#4d6b2c', '#7f9a45'); fl = [P.plain('petal_red', '#c8342c', 0.6, 0.2, soft=0.3), P.plain('petal_yellow', '#eab02e', 0.6, 0.2, soft=0.3), P.plain('petal_pink', '#e58fa2', 0.6, 0.2, soft=0.3)]
    for i in range(5): a = i * 2.4; r = 0.022 + 0.012 * (i % 3); q = (x + r * math.cos(a) * 1.4, y + r * math.sin(a), z + 0.155 + 0.018 * (i % 3)); b.tube([(x, y, z + 0.095), q], 0.0022, lf, 3); spheroid(b, *q, 0.014, fl[i % 3], 6, 2, 0.8, False)
    for i in range(4): a = i * 1.7 + .5; leaf_(b, (x, y, z + 0.10), (math.cos(a), math.sin(a), 0.9), 0.06, 0.020, lf)


def leaf_(b, p, d, L, w, m, bend=0.25, two=True):
    """Single leaf: folded along the middle, bent at the tip."""
    p, d = np.asarray(p, float), np.asarray(d, float); d /= np.linalg.norm(d); sd = np.cross(d, (0, 0, 1.0)); n = np.linalg.norm(sd); sd = np.array([1.0, 0, 0]) if n < 1e-4 else sd / n; up = np.cross(sd, d); a, c, e = p, p + d * L * 0.5 + up * L * bend * 0.35, p + d * L + up * L * -bend * 0.4; l, r = c - sd * w / 2 + up * w * 0.12, c + sd * w / 2 + up * w * 0.12; rn = float(b.r.random())
    for q, t in (((a, r, e), ((0.5, 0), (1, 0.5), (0.5, 1))), ((a, e, l), ((0.5, 0), (0.5, 1), (0, 0.5)))):
        b.face(q, m, t, rn)
        if two: b.face(q, m, t, rn, True)


def stools_tavla(name='stools_tavla', seed=37):
    """Two low stools, a small table with an open backgammon board (tavla), dice and tea."""
    b = B(name, seed); s = Set(); h = 0.385
    for sx in (-1, 1):
        for sy in (-1, 1): beam(b, (sx * 0.27, sy * 0.21, 0), (sx * 0.27, sy * 0.21, h - 0.02), 0.034, 0.034, s.oak, (0, 1, 0))
        rbox(b, sx * 0.27 - 0.012, sx * 0.27 + 0.012, -0.20, 0.20, h - 0.085, h - 0.022, s.oak, 0.004, '', 'y'); rbox(b, -0.26, 0.26, sx * 0.21 - 0.012, sx * 0.21 + 0.012, h - 0.085, h - 0.022, s.oak, 0.004)
    for i in range(4): rbox(b, -0.33, 0.33, -0.27 + 0.136 * i, -0.27 + 0.136 * i + 0.132, h - 0.022, h, s.oak, 0.005)
    N = 640; im = canvas(N, N, '#8a552c'); d = P_draw(im); g = N / 640
    for i in range(0, N, 16): d.line([(i, 0), (i + 40, N)], fill='#7d4a25', width=3)
    d.rectangle([24, 24, N - 25, N - 25], outline='#e8d9b5', width=5)
    for half in (0, 1):
        y0, y1 = (40, 304) if half == 0 else (336, 600); d.rectangle([40, y0, N - 41, y1], fill='#b98350')
        for i in range(12):
            x0 = 40 + i * 46.6; c = '#5b2c16' if (i + half) % 2 else '#efe0bb'; d.polygon([(x0 + 3, y0), (x0 + 43, y0), (x0 + 23, y0 + 118)], fill=c); c = '#efe0bb' if (i + half) % 2 else '#5b2c16'; d.polygon([(x0 + 3, y1), (x0 + 43, y1), (x0 + 23, y1 - 118)], fill=c)
    for cx in (N / 2,):
        for k in range(3): d.regular_polygon((cx, 172 if k == 0 else 468 if k == 1 else -99, 20), 8, fill='#efe0bb')
    d.rectangle([30, 306, N - 31, 334], fill='#6b3c1e'); brd = P.printed('tavla', im, 0.15, 0.35, 0.5); w = 0.235; z = h + 0.040
    with b.at(rot=7, x=-0.01):
        b.quad((-w, -w, h + 0.022), (w, -w, h + 0.022), (w, w, h + 0.022), (-w, w, h + 0.022), brd)
        for y0, y1 in ((-w, -w + 0.014), (w - 0.014, w), (-0.012, 0.012)): rbox(b, -w, w, y0, y1, h, z, s.walnut, 0.003, 'u')
        for x0, x1 in ((-w, -w + 0.014), (w - 0.014, w)): rbox(b, x0, x1, -w, w, h, z, s.walnut, 0.003, 'u', 'y')
        cream, dark = P.plain('checker_white', '#f0e5c8', 0.25, 0.5, 0.6), P.plain('checker_black', '#33201a', 0.25, 0.5, 0.6); cx = lambda i: -w + 0.0147 + 0.0171 + i * 0.03425; r = 0.0150
        for i, side, n_, m in ((0, 1, 5, cream), (4, 1, 3, dark), (6, 1, 5, dark), (11, 1, 2, cream), (0, -1, 4, dark), (4, -1, 2, cream), (6, -1, 5, cream), (9, -1, 1, dark), (11, -1, 2, dark), (7, 1, 1, cream)):
            for k in range(n_): turn_at(b, cx(i), side * (w - 0.032 - k * 0.0305), h + 0.022, [(r, 0), (r, 0.007), (r * 0.7, 0.009), (r * 0.62, 0.0075), (0, 0.0075)], m, 8)
        for x, y, a in ((0.05, 0.035, 20), (0.085, -0.045, 50)):
            with b.at(x=x, y=y, z=h + 0.022, rot=a): rbox(b, -0.006, 0.006, -0.006, 0.006, 0, 0.012, s.china, 0.002, 'u')
    tea(b, -0.285, -0.205, h, s); tea(b, 0.285, 0.20, h, s, 0.6)
    with b.at(x=-0.62, y=-0.05, rot=12): stool(b, s)
    with b.at(x=0.62, y=0.06, rot=-10): stool(b, s)
    b.extras = dict(kind='prop'); return b


# ---------------------------------------------------------------------------------------------------- carts of street sellers
def spoked(b, x, y, z, r, s, rim=None, tyre_=None, n=24, spokes=14, w=0.045, hub=None, flat=False):
    """Spoked wheel standing in the x-z plane with its outer face at y − w/2; wooden (flat) or bicycle style."""
    rim, tyre_ = rim or s.red, tyre_ or P.rubber('cartrubber', '#2a2b2e', 0, 0.5); t = r * (0.10 if flat else 0.055)
    with b.at(x=x, y=y, z=z, rx=90):
        turn(b, [(r * 0.93, -w / 2), (r - 0.006, -w / 2), (r, -w / 2 + 0.006), (r, w / 2 - 0.006), (r - 0.006, w / 2), (r * 0.93, w / 2)], tyre_, n); turn(b, [(r * 0.93, w / 2 - 0.004), (r * 0.93 - t, w / 2 - 0.006), (r * 0.93 - t, -w / 2 + 0.006), (r * 0.93, -w / 2)], rim, n)
        turn(b, [(r * 0.13, -w / 2 - 0.02), (r * 0.13, w / 2 + 0.005), (r * 0.09, w / 2 + 0.018), (r * 0.05, w / 2 + 0.022), (0, w / 2 + 0.024)], hub or s.black, 10)
        for i in range(spokes):
            a = TAU * i / spokes; c, q = math.cos(a), math.sin(a)
            if flat: beam(b, (c * r * 0.10, q * r * 0.10, 0), (c * (r * 0.93 - t), q * (r * 0.93 - t), 0), 0.026, 0.026, rim, (0, 0, 1), 0.005, 'lr')
            else: k = 0.012 * (1 if i % 2 else -1); b.tube([(c * r * 0.10, q * r * 0.10, k), (c * (r * 0.93 - t), q * (r * 0.93 - t), 0)], 0.0045, rim, 4)


def simit_ring(b, x, y, z, s, m, tilt=0.0, rot=0.0, R=0.062, r=0.0155, n=10):
    with b.at(x=x, y=y, z=z, rot=rot, rx=tilt): b.tube([(R * math.cos(a), R * math.sin(a), 0.004 * math.sin(a * 5)) for a in np.arange(n) * TAU / n], r, m, 5, closed=True)


def simit_cart(name='simit_cart', seed=38):
    """Red simit cart with a glass case, brass fittings and a striped awning, 1.9 m long, 2.1 m high."""
    b = B(name, seed); s = Set(); x0, x1, y0, y1 = -0.62, 0.70, -0.33, 0.33; red = P.timber('cartred', '#8a5a33', 0.2, 8, 0.0, '#b3261e', 0.25, rough=0.45); cr = P.timber('cartcream', '#a07a50', 0.2, 9, 0.0, '#efe0bd', 0.3, rough=0.5); sm = P.crust()
    # frame and body
    for y in (y0 + 0.02, y1 - 0.02): beam(b, (-1.02, y, 0.56), (x1, y, 0.56), 0.045, 0.055, red); b.tube([(-1.02, y, 0.56), (-1.16, y, 0.575)], 0.017, s.brass, 7, caps=True)
    b.tube([(-1.10, y0 + 0.02, 0.57), (-1.10, y1 - 0.02, 0.57)], 0.016, s.walnut, 7); rbox(b, x0, x1, y0, y1, 0.585, 0.60, red, 0.004); im = canvas(1024, 256, '#b3261e'); d = P_draw(im); d.rounded_rectangle([14, 14, 1009, 241], 26, outline='#f0d79a', width=6); d.rounded_rectangle([26, 26, 997, 229], 20, outline='#f0d79a', width=2); write(im, 'TAZE SİMİT', (512, 134), 178, '#fbeecb', 'BarlowCondensed-800i', spacing=10, max_width=760, stroke=3, stroke_color='#5d120d')
    for cx in (92, 932): d.ellipse([cx - 44, 84, cx + 44, 172], outline='#e6a94c', width=17); [d.ellipse([cx + 35 * math.cos(a) - 4, 128 + 35 * math.sin(a) - 4, cx + 35 * math.cos(a) + 4, 128 + 35 * math.sin(a) + 4], fill='#fff0c8') for a in np.arange(16) * TAU / 16]
    side = P.printed('simit_side', im, 0.22, 0.42, 0.4); b.quad((x0, y0, 0.60), (x1, y0, 0.60), (x1, y0, 0.90), (x0, y0, 0.90), side); b.box(x0, x1, y0, y1, 0.60, 0.90, red, 'fut'); rbox(b, x0 - 0.025, x1 + 0.025, y0 - 0.028, y1 + 0.02, 0.90, 0.925, cr, 0.007); beam(b, (x0, y0 - 0.006, 0.607), (x1, y0 - 0.006, 0.607), 0.018, 0.022, cr)
    # glass case: posts, sill, shelf, roof
    zt = 1.52
    for x in (x0 + 0.02, 0.04, x1 - 0.02):
        for y in (y0 + 0.02, y1 - 0.02): rbox(b, x - 0.014, x + 0.014, y - 0.014, y + 0.014, 0.925, zt, s.brass, 0.004, 'ut', 'z')
    for y in (y0 + 0.02, y1 - 0.02): rbox(b, x0, x1, y - 0.012, y + 0.012, 0.925, 0.950, s.brass, 0.004)
    rbox(b, x0 + 0.01, x1 - 0.01, y0 + 0.04, y1 - 0.03, 1.215, 1.228, s.glass, 0.003); b.box(x0, x1, y0, y1, 0.924, 0.929, S.cloth('simitcloth', '#f4efe2', '#c8453c', 'check', 14, soft=0), 'fblru'); b.box(x0 - 0.01, x1 + 0.01, y1 - 0.012, y1 - 0.004, 0.93, zt, cr, 'blrtu')
    # simits: stacks below, leaning rows above, some pastries
    for x, y, n_ in ((-0.50, -0.20, 5), (-0.35, -0.17, 6), (-0.20, -0.21, 4), (-0.06, -0.17, 5)):
        for i in range(n_): simit_ring(b, x + b.r.uniform(-.008, .008), y + b.r.uniform(-.008, .008), 0.947 + 0.028 * i, s, sm, b.r.uniform(-5, 5), b.r.uniform(0, 90))
    for i in range(9): simit_ring(b, 0.12 + 0.062 * i, -0.16, 1.002, s, sm, 72, 90 + b.r.uniform(-9, 9))
    for i in range(7): simit_ring(b, -0.52 + 0.078 * i, -0.14, 1.300, s, sm, 72, 90 + b.r.uniform(-9, 9))
    po = P.fruit('pogaca', '#d08a3a', '#b8691f', 0.4, spots=0.4, spot='#3a2413', coat=0.3)
    for i in range(6):
        for j in range(2): spheroid(b, 0.13 + 0.095 * i, -0.21 + 0.11 * j, 1.240, 0.046, po, 8, 3, 0.8)
    # roof with awning
    rbox(b, x0 - 0.04, x1 + 0.04, y0 - 0.04, y1 + 0.04, zt, zt + 0.030, red, 0.008); st = P.cloth('simitawning', '#c02a20', '#f6eedb', 'stripe', 9, soft=0.45, hem=False, wash=0.3); ax0, ax1, zr = x0 - 0.20, x1 + 0.20, 1.98
    for x in (x0 + 0.02, x1 - 0.02): b.tube([(x, 0.0, zt), (x, 0.0, zr - 0.02)], 0.012, s.brass, 7)
    ez = lambda u: 1.68 + 0.012 * math.cos(u * TAU * 4.5)
    for sg in (-1, 1): f = (lambda u, v, sg=sg: (ax0 + (ax1 - ax0) * (u if sg < 0 else 1 - u), sg * 0.56 * (1 - v), ez(u) + (zr - ez(u)) * v - 0.035 * math.sin(math.pi * v))); b.sheet(f, 9, 3, st, uvs=(1, 1)); b.sheet(lambda u, v, f=f: tuple(np.array(f(1 - u, v)) - np.array([0, 0, 0.006])), 9, 2, st, uvs=(1, 1))
    b.tube([(ax0 - 0.01, 0, zr + 0.004), (ax1 + 0.01, 0, zr + 0.004)], 0.013, s.walnut, 7, caps=True)
    with b.moving(wind=lambda p: 0.25 * (1.68 - p[2]) / 0.12):
        for sg in (-1, 1):
            for i in range(9):
                a, c = ax0 + (ax1 - ax0) * i / 9, ax0 + (ax1 - ax0) * (i + 1) / 9; za, zc = ez(i / 9), ez((i + 1) / 9); Pp = [(a, za), *[(a + (c - a) * t, min(za, zc) - 0.075 - 0.045 * math.sin(math.pi * t)) for t in (0.0, 0.25, 0.5, 0.75, 1.0)], (c, zc)]; m = P.cloth('val_red', '#c02a20', soft=0.45, hem=False) if i % 2 == 0 else P.cloth('val_cream', '#f6eedb', soft=0.45, hem=False)
                pp = [(x, sg * 0.562, z) for x, z in Pp]; b.face(pp, m, [((x - a) / (c - a), 0.5) for x, _ in Pp]); b.face(pp, m, [((x - a) / (c - a), 0.5) for x, _ in Pp], flip=True)
    if P.night(): b.light(0.0, -0.05, 1.46, '#ffdca8', 0.7, 0.05)
    turn_at(b, 0.02, 0.0, 1.41, [(0, 0), (0.030, 0.012), (0.036, 0.035), (0.016, 0.075), (0.012, 0.11)], s.lampg, 9)
    # wheels, legs, brass bell, bucket with tongs and paper
    wood = P.timber('wheelred', '#8a5a33', 0.3, 12, 0.0, '#a8261e', 0.45)
    for y in (y0 - 0.055, y1 + 0.055): spoked(b, 0.38, y, 0.33, 0.33, s, wood, P.shine('ironband', '#4b4a4a', 0.4, 4.0, 0.7, rust=0.5), 24, 12, 0.045, s.brass, True)
    b.tube([(0.38, y0 - 0.05, 0.33), (0.38, y1 + 0.05, 0.33)], 0.018, s.black, 7)
    for y in (y0 + 0.03, y1 - 0.03): beam(b, (0.38, y, 0.33), (0.38, y, 0.54), 0.05, 0.05, red, (0, 1, 0)); beam(b, (-0.52, y, 0.0), (-0.52, y, 0.54), 0.045, 0.045, red, (0, 1, 0)); b.tube([(-0.50, y, 0.16), (-0.10, y, 0.53)], 0.010, s.black, 5)
    turn_at(b, -0.80, y0 + 0.02, 0.590, [(0.034, 0), (0.036, 0.008), (0.030, 0.026), (0.012, 0.038), (0, 0.046)], s.brass, 10)
    pk = P.plain('paperbags', '#c9a878', 0.85, 0.1, vary=0.12); [rbox(b, 0.71 + 0.0 * i, 0.72 + 0.015, -0.20, 0.02, 0.63 + 0.01 * i, 0.80, pk, 0.003) for i in range(1)]
    b.extras = dict(kind='prop'); return b
