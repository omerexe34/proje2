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
        s.iron = castiron('iron_green', '#1f3a33'); s.black = castiron('iron_black', '#26282b'); s.brass = P.shine('brass', '#b9852c', 0.26, 2.6, 0.4); s.steel = P.shine('steel', '#6a6e72', 0.32, 6.0, 0.5, rust=0.2); s.zinc = S.metal('zinc', '#9aa0a3', 0.10, 5, gloss=0.42, bare=True)
        s.oak = P.timber('oak', '#a9794c', 0.30, 1); s.old = P.timber('oldwood', '#8f7252', 0.65, 2); s.walnut = P.timber('walnut', '#6b4226', 0.12, 3, rough=0.5); s.bent = P.timber('bentwood', '#7a4524', 0.05, 4, rough=0.36, knots=0.0); s.crate = P.timber('cratewood', '#c79f68', 0.30, 5, knots=1.0); s.rush = P.rush()
        s.lampg = P.lampglass('lampglass', '#ffd49a', 6.0); s.tea = P.plain('tea', '#a5340c', 0.06, 0.6, 1.0, vary=0.05, dirt=0.1); s.glass = P.plain('glassrim', '#dfe7e4', 0.06, 0.8, 1.0, vary=0.04, dirt=0.1); s.china = P.plain('china', '#f3efe6', 0.15, 0.6, 0.8, vary=0.04, dirt=0.3); s.red = P.plain('redpaint', '#b3261e', 0.35, 0.5, 0.5); s.cream = P.plain('creampaint', '#efe3c8', 0.4, 0.5, 0.4)
        s.white = P.plain('whiteplastic', '#ecebe5', 0.45, 0.4, 0.2); s.dark = P.plain('darkplastic', '#22252a', 0.5, 0.4); s.terra = P.plain('terracotta', '#b8643c', 0.85, 0.25, vary=0.22, dirt=0.6, grain=0.15); s.rope = P.plain('rope', '#b79a6a', 0.9, 0.1, grain=0.5)


def bar4(b, p, q, w, h, m, up=(0, 0, 1)):
    """Plain square bar without ends (8 triangles)."""
    M4, L = P.frame(p, q, up)
    with b.at(m=M4): b.box(0, L, -w / 2, w / 2, -h / 2, h / 2, m, 'lr')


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
    with b.at(x=x, y=y, z=z): turn(b, [(0.024, 0.0), (0.052, 0.009), (0.028, 0.006), (0, 0.006)], s.china, 8); turn(b, [(0.021, 0.008), (0.022, 0.016), (0.0165, 0.045), (0.0225, 0.045 + 0.030 * full), (0.027, 0.092, s.glass), (0.021, 0.045 + 0.030 * full, s.glass), (0, 0.045 + 0.030 * full)], s.tea, 7)


def chair(b, s, wood=None, seat=None, h=0.45, w=0.40, top=0.88):
    """Tea-house chair with a rush seat; the sitter looks to +x."""
    m = wood or s.bent; r = 0.0165; d = 0.40; x0, x1 = -d / 2, d / 2; y = w / 2
    for sy in (-1, 1):
        b.tube([(x1 + 0.015, sy * (y + 0.005), 0), (x1 - 0.005, sy * (y - 0.015), h + 0.005)], [r * 0.75, r * 1.1], m, 6, caps=True); b.tube([(x0 - 0.055, sy * (y + 0.005), 0), (x0 + 0.005, sy * (y - 0.015), h * 0.55), (x0 + 0.005, sy * (y - 0.018), h + 0.06), (x0 - 0.045, sy * (y - 0.02), top - 0.12), (x0 - 0.075, sy * (y - 0.022), top)], [r * 0.8, r * 1.1, r * 1.15, r, r * 0.75], m, 6, caps=True)
        for z in (0.14, 0.27): b.tube([(x0 - 0.02, sy * (y - 0.002), z), (x1 + 0.005, sy * (y - 0.005), z)], 0.010, m, 4)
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
        turn(b, [(0.0, -0.05), (0.028, -0.030), (0.034, 0.0), (0.092, 0.020), (0.092, 0.034), (0.080, 0.036)], m, n, sharp=True); turn(b, [(0.080, 0.036), (0.132, 0.330)], s.lampg, n, smooth=False); a = np.arange(n) * TAU / n
        for t in a: b.tube([(0.084 * math.cos(t), 0.084 * math.sin(t), 0.030), (0.137 * math.cos(t), 0.137 * math.sin(t), 0.335)], 0.0075, m, 4)
        turn(b, [(0.136, 0.324), (0.153, 0.330), (0.153, 0.346), (0.085, 0.402), (0.062, 0.410), (0.062, 0.445), (0.078, 0.450), (0.016, 0.495), (0.024, 0.525), (0, 0.565)], m, n, sharp=False)
        for t in a: c, q = math.cos(t), math.sin(t); b.tube([(0.150 * c, 0.150 * q, 0.340), (0.156 * c, 0.156 * q, 0.374)], [0.008, 0.002], m, 3)
        if P.night(): b.light(0, 0, 0.19, '#ffd9a4', power, 0.07)


def scroll(b, path, r0, r1, m, turns=1.25, side=1, ax=(1, 0), rad=0.09, n=11, nn=4):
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
    turn(b, [(0.128, 0.77), (0.105, 0.83), (0.088, 0.95), (0.104, 1.00), (0.078, 1.05), (0.070, 1.10), (0.052, 2.78), (0.074, 2.83), (0.074, 2.87), (0.050, 2.94), (0.078, 3.10), (0.040, 3.24), (0.034, 3.62), (0.050, 3.65), (0.028, 3.72), (0.040, 3.78), (0.010, 3.93), (0.0, 4.02)], fl, 12)
    for i in range(8): a = TAU * i / 8 + 0.2; c, q = math.cos(a), math.sin(a); skin(b, [[(c * r - q * w, q * r + c * w, z) for w in (-ww, 0, ww)] for r, z, ww in ((0.062, 2.96, 0.022), (0.090, 3.04, 0.030), (0.118, 3.09, 0.020), (0.128, 3.075, 0.006))], m)   # leaf collar
    for sx in (-1, 1):
        A = spline([(0.03, 3.13), (0.20, 3.08), (0.40, 3.16), (0.56, 3.33), (0.62, 3.50)], 3); b.tube([(sx * a, 0, z) for a, z in A], [0.026 - 0.010 * i / (len(A) - 1) for i in range(len(A))], m, 6); scroll(b, spline([(0.45, 3.205), (0.36, 3.24), (0.26, 3.33)], 3), 0.013, 0.007, m, 1.3, 1 if sx > 0 else 1, (sx, 0), 0.075); scroll(b, spline([(0.14, 3.09), (0.19, 3.00), (0.28, 2.95)], 2), 0.012, 0.006, m, 1.2, 1, (sx, 0), 0.055); scroll(b, spline([(0.50, 3.25), (0.57, 3.24), (0.63, 3.29)], 2), 0.010, 0.006, m, 1.1, 1, (sx, 0), 0.038, 8)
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
    with b.moving(wind=lambda p: 0.25 * max(0.0, (-p[0] - 0.08) / 0.6)): P.cloth2(b, lambda u, v: (-0.66 + 0.57 * u, 0.018 * math.sin(v * 7 + u * 3) * (1 - abs(2 * v - 1)), 2.62 + 1.68 * v), 3, 7, ban)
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
        for L in (spline([(-0.30, 0.0), (-0.27, 0.12), (-0.24, 0.28), (-0.27, 0.42), (-0.10, 0.42), (0.14, 0.395), (0.21, 0.52), (0.27, 0.70), (0.33, 0.88)], 1), spline([(0.30, 0.0), (0.24, 0.12), (0.13, 0.28), (0.15, 0.395)], 3), spline([(-0.25, 0.43), (-0.29, 0.55), (-0.25, 0.64), (-0.12, 0.655), (0.05, 0.63), (0.235, 0.64)], 2), spline([(-0.265, 0.12), (-0.10, 0.20), (0.05, 0.20), (0.22, 0.12)], 2)): sweep(b, pt(L), bar, s.black, up=(1, 0, 0), caps=True)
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
    c1, c2 = P.kilim('kilim_a', 1), P.cloth('cushion_b', '#d9a13a', '#8a3a2a', 'stripe', 7, soft=0); cushion(b, -0.44, -0.02, 0.432, 0.46, 0.42, 0.075, c1); cushion(b, 0.05, -0.02, 0.432, 0.44, 0.42, 0.07, c2)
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


def leaf_(b, p, d, L, w, m, bend=0.25, two=False):
    """Single leaf: folded along the middle, bent at the tip."""
    p, d = np.asarray(p, float), np.asarray(d, float); d /= np.linalg.norm(d); sd = np.cross(d, (0, 0, 1.0)); n = np.linalg.norm(sd); sd = np.array([1.0, 0, 0]) if n < 1e-4 else sd / n; up = np.cross(sd, d); a, c, e = p, p + d * L * 0.5 + up * L * bend * 0.35, p + d * L + up * L * -bend * 0.4; l, r = c - sd * w / 2 + up * w * 0.12, c + sd * w / 2 + up * w * 0.12; rn = float(b.r.random())
    for q, t in (((a, r, e), ((0.5, 0), (1, 0.5), (0.5, 1))), ((a, e, l), ((0.5, 0), (0.5, 1), (0, 0.5)))):
        n = np.cross(q[1] - q[0], q[2] - q[0]); b.face(q, m, t, rn, not two and n @ np.array([0.05, -1.0, 0.45]) < 0)                              # turned to the camera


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
            for k in range(n_): turn_at(b, cx(i), side * (w - 0.032 - k * 0.0305), h + 0.022, [(r, 0), (r, 0.0075), (0, 0.0090)], m, 8)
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
        turn(b, [(r * 0.93, -w / 2), (r, -w / 2), (r, w / 2), (r * 0.93, w / 2)], tyre_, n); turn(b, [(r * 0.93, w / 2 - 0.004), (r * 0.93 - t, w / 2 - 0.006), (r * 0.93 - t, -w / 2 + 0.006), (r * 0.93, -w / 2)], rim, n)
        turn(b, [(r * 0.13, -w / 2 - 0.02), (r * 0.13, w / 2 + 0.005), (r * 0.09, w / 2 + 0.018), (r * 0.05, w / 2 + 0.022), (0, w / 2 + 0.024)], hub or s.black, 10)
        for i in range(spokes):
            a = TAU * i / spokes; c, q = math.cos(a), math.sin(a)
            if flat: bar4(b, (c * r * 0.10, q * r * 0.10, 0), (c * (r * 0.93 - t), q * (r * 0.93 - t), 0), 0.026, 0.026, rim)
            else: k = 0.012 * (1 if i % 2 else -1); b.tube([(c * r * 0.10, q * r * 0.10, k), (c * (r * 0.93 - t), q * (r * 0.93 - t), 0)], 0.0045, rim, 4)


def simit_ring(b, x, y, z, s, m, tilt=0.0, rot=0.0, R=0.062, r=0.0165, n=8):
    with b.at(x=x, y=y, z=z, rot=rot, rx=tilt): b.tube([(R * math.cos(a), R * math.sin(a), 0.004 * math.sin(a * 5)) for a in np.arange(n) * TAU / n], r, m, 4, closed=True)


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
    for x, y, n_ in ((-0.50, -0.20, 4), (-0.35, -0.17, 5), (-0.20, -0.21, 3), (-0.06, -0.17, 4)):
        for i in range(n_): simit_ring(b, x + b.r.uniform(-.008, .008), y + b.r.uniform(-.008, .008), 0.947 + 0.028 * i, s, sm, b.r.uniform(-5, 5), b.r.uniform(0, 90))
    for i in range(9): simit_ring(b, 0.12 + 0.062 * i, -0.16, 1.002, s, sm, 72, 90 + b.r.uniform(-9, 9))
    for i in range(7): simit_ring(b, -0.52 + 0.078 * i, -0.14, 1.300, s, sm, 72, 90 + b.r.uniform(-9, 9))
    po = P.fruit('pogaca', '#d08a3a', '#b8691f', 0.4, spots=0.4, spot='#3a2413', coat=0.3)
    for i in range(6):
        for j in range(2): spheroid(b, 0.13 + 0.095 * i, -0.21 + 0.11 * j, 1.240, 0.046, po, 7, 2, 0.8)
    # roof with awning
    rbox(b, x0 - 0.04, x1 + 0.04, y0 - 0.04, y1 + 0.04, zt, zt + 0.030, red, 0.008); st = P.cloth('simitawning', '#c02a20', '#f6eedb', 'stripe', 9, soft=0.45, hem=False, wash=0.3); ax0, ax1, zr = x0 - 0.20, x1 + 0.20, 1.98
    for x in (x0 + 0.02, x1 - 0.02): b.tube([(x, 0.0, zt), (x, 0.0, zr - 0.02)], 0.012, s.brass, 7)
    ez = lambda u: 1.68 + 0.012 * math.cos(u * TAU * 4.5)
    for sg in (-1, 1): f = (lambda u, v, sg=sg: (ax0 + (ax1 - ax0) * (u if sg < 0 else 1 - u), sg * 0.56 * (1 - v), ez(u) + (zr - ez(u)) * v - 0.035 * math.sin(math.pi * v))); P.cloth2(b, f, 9, 3, st)
    b.tube([(ax0 - 0.01, 0, zr + 0.004), (ax1 + 0.01, 0, zr + 0.004)], 0.013, s.walnut, 7, caps=True)
    with b.moving(wind=lambda p: 0.25 * (1.68 - p[2]) / 0.12):
        for sg in (-1, 1):
            for i in range(9):
                a, c = ax0 + (ax1 - ax0) * i / 9, ax0 + (ax1 - ax0) * (i + 1) / 9; za, zc = ez(i / 9), ez((i + 1) / 9); Pp = [(a, za), *[(a + (c - a) * t, min(za, zc) - 0.075 - 0.045 * math.sin(math.pi * t)) for t in (0.0, 0.25, 0.5, 0.75, 1.0)], (c, zc)]; m = P.cloth('val_red', '#c02a20', soft=0.45, hem=False) if i % 2 == 0 else P.cloth('val_cream', '#f6eedb', soft=0.45, hem=False)
                [b.face([(x, sg * 0.562 + o, z) for x, z in Pp], m, [((x - a) / (c - a), 0.5) for x, _ in Pp], flip=fl) for o, fl in ((0.002, True), (-0.002, False))]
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


def crate(b, x0, x1, y0, y1, z, h, m, floor=True, t=0.008, gaps=3, label=None):
    """Light wooden box of thin boards: corner posts inside, boards with gaps outside."""
    hh = (h - 0.010 * (gaps - 1)) / gaps
    for i in range(gaps):
        z0 = z + i * (hh + 0.010); z1 = z0 + hh; rbox(b, x0, x1, y0, y0 + t, z0, z1, m, 0.0025, 'b'); b.box(x0, x1, y1 - t, y1, z0, z1, m, 'b'); b.box(x0, x0 + t, y0 + t, y1 - t, z0, z1, m, 'fb'); b.box(x1 - t, x1, y0 + t, y1 - t, z0, z1, m, 'fb')
    for x in (x0 + t, x1 - t - 0.022):
        for y in (y0 + t, y1 - t - 0.022): b.box(x, x + 0.022, y, y + 0.022, z, z + h + 0.022, m, 'u')
    if floor: b.quad((x0, y0, z + 0.008), (x1, y0, z + 0.008), (x1, y1, z + 0.008), (x0, y1, z + 0.008), m)
    if label: b.quad((x0 + (x1 - x0) * 0.22, y0 - 0.0015, z + h * 0.18), (x1 - (x1 - x0) * 0.22, y0 - 0.0015, z + h * 0.18), (x1 - (x1 - x0) * 0.22, y0 - 0.0015, z + h * 0.84), (x0 + (x1 - x0) * 0.22, y0 - 0.0015, z + h * 0.84), label)


def tub(b, x0, x1, y0, y1, z, h, m, t=0.012, lip=0.018):
    """Plastic market crate: ribs, a thick rim and grips."""
    b.box(x0, x1, y0, y1, z, z + h, m, 'tu'); b.box(x1 - t, x0 + t, y1 - t, y0 + t, z + h * 0.2, z + h, m, 'tu') if False else None
    for a, c, y, s in ((x0, x1, y0, -1), (x0, x1, y1, 1)): rbox(b, a - lip, c + lip, y - (lip if s < 0 else 0), y + (lip if s > 0 else 0), z + h - 0.028, z + h, m, 0.004, 'b' if s < 0 else 'f')
    for x, s in ((x0, -1), (x1, 1)): b.box(x - (lip if s < 0 else 0), x + (lip if s > 0 else 0), y0, y1, z + h - 0.028, z + h, m, 'fb')
    n = max(3, int((x1 - x0) / 0.075))
    for i in range(n + 1): x = x0 + (x1 - x0) * i / n; b.box(x - 0.005, x + 0.005, y0 - 0.009, y0, z, z + h - 0.026, m, 'btu')
    n = max(2, int((y1 - y0) / 0.075))
    for i in range(n + 1): y = y0 + (y1 - y0) * i / n; b.box(x0 - 0.009, x0, y - 0.005, y + 0.005, z, z + h - 0.026, m, 'rtu')
    for y, k in ((y0 + t, 1), (y1 - t, -1)): b.quad((x1, y, z + h - 0.10), (x0, y, z + h - 0.10), (x0, y, z + h), (x1, y, z + h), m) if k > 0 else b.quad((x0, y, z + h - 0.10), (x1, y, z + h - 0.10), (x1, y, z + h), (x0, y, z + h), m)
    b.quad((x0 + t, y1, z + h - 0.10), (x0 + t, y0, z + h - 0.10), (x0 + t, y0, z + h), (x0 + t, y1, z + h), m, None) if False else None


def heap(b, x0, x1, y0, y1, z, r, mats, dome=0.05, n=7, m=3, sq=1.0, jit=0.25, top=True):
    """Fruit piled up in a box: staggered rows, higher in the middle."""
    ny = max(1, int((y1 - y0) / (r * 1.72))); nx = max(1, int((x1 - x0) / (r * 2.0)))
    for j in range(ny):
        for i in range(nx - (j % 2)):
            x = x0 + r + (x1 - x0 - 2 * r) * ((i + 0.5 * (j % 2)) / max(1, nx - 1)); y = y0 + r + (y1 - y0 - 2 * r) * (j / max(1, ny - 1) if ny > 1 else 0.5); u, v = (x - x0) / (x1 - x0) * 2 - 1, (y - y0) / (y1 - y0) * 2 - 1; k = b.r.uniform(0.9, 1.08); spheroid(b, x + b.r.uniform(-jit, jit) * r * 0.5, y + b.r.uniform(-jit, jit) * r * 0.4, z + dome * (1 - u * u) * (1 - v * v * 0.6) + b.r.uniform(-.10, .16) * r, r * k, mats[int(b.r.integers(len(mats)))], n, m, sq, top)


def price(b, x, y, z, text, name, rot=0, w=0.15, h=0.10):
    """Handwritten price card on a little stick."""
    im = canvas(300, 200, '#f6efdb'); d = P_draw(im); d.rectangle([6, 6, 293, 193], outline='#c2281e', width=8); a, c = text; write(im, a, (150, 68), 66, '#1f2126', 'BarlowCondensed-700i', max_width=262); write(im, c, (150, 142), 78, '#c2281e', 'BarlowCondensed-800i', max_width=262); m = P.printed('price_' + name, im, 0.12, 0.6)
    with b.at(x=x, y=y, z=z, rot=rot, rx=-10): b.box(-0.006, 0.006, 0.002, 0.008, -0.10, 0.01, P.plain('stick', '#c9a878', 0.8), 'bu'); P.plate(b, -w / 2, w / 2, 0, h, 0, m, 0.003)


FRUIT = dict(orange=('#e8860f', '#f2a024', 0.45), lemon=('#e9c424', '#f2d64a', 0.4), tomato=('#c2210f', '#dd4320', 0.18), aubergine=('#2c1838', '#3f2350', 0.16), pepper=('#3f7a1f', '#79a52c', 0.25), potato=('#b48c56', '#c9a56c', 0.8), onion=('#b0662a', '#cf8a42', 0.4), apple=('#a81c1c', '#d8c03a', 0.25), fig=('#3d2440', '#5a3a4e', 0.6), quince=('#d9b52c', '#e6c84a', 0.6), melon=('#2f5a28', '#5d8a3c', 0.35))


def fr(k): a, c, r = FRUIT[k]; return P.fruit('fr_' + k, a, c, r, stem={'orange': '#6b7a2a', 'tomato': '#3f6a24', 'lemon': '#8a9a34', 'quince': '#6a5426', 'apple': '#5a3a1e'}.get(k), coat=0.6 if k in ('tomato', 'aubergine', 'pepper', 'apple') else 0.0)


def fruit_crate(kind, name, seed, r, label, col, n=7, m=3, sq=1.0, leaves=0):
    b = B(name, seed); s = Set(); im = canvas(400, 200, '#f1e6c8'); d = P_draw(im); d.rectangle([0, 0, 400, 200], fill=col); d.ellipse([20, 20, 180, 180], fill='#f6e9c6'); d.ellipse([44, 44, 156, 156], fill=FRUIT[kind][0]); d.polygon([(100, 44), (128, 22), (150, 34), (118, 52)], fill='#4e7a2c'); write(im, label, (288, 72), 74, '#fbf3dc', 'BarlowCondensed-800i', max_width=200); write(im, 'BİRİNCİ', (288, 126), 46, '#fbf3dc', max_width=200); write(im, 'KALİTE', (288, 164), 40, '#fbf3dc', max_width=200); lab = P.printed('label_' + kind, im, 0.25, 0.45)
    with b.at(rot=float(b.r.uniform(-6, 6))):
        crate(b, -0.27, 0.27, -0.18, 0.18, 0, 0.20, s.crate, True, label=lab); heap(b, -0.255, 0.255, -0.165, 0.165, 0.165, r, [fr(kind)], 0.050, n, m, sq); lf = S.leaf('fruitleaf', '#41661f', '#7fa03a')
        for i in range(leaves): leaf_(b, (b.r.uniform(-.2, .2), b.r.uniform(-.14, .08), 0.235 + b.r.uniform(0, .03)), (b.r.uniform(-1, 1), b.r.uniform(-1, .2), 0.35), 0.075, 0.034, lf)
    b.extras = dict(kind='prop'); return b


def crate_orange(name='crate_orange', seed=41): return fruit_crate('orange', name, seed, 0.042, 'PORTAKAL', '#2d6a4a', leaves=7)
def crate_tomato(name='crate_tomato', seed=42): return fruit_crate('tomato', name, seed, 0.038, 'DOMATES', '#a8261e', sq=0.84, leaves=3)
def crate_lemon(name='crate_lemon', seed=43): return fruit_crate('lemon', name, seed, 0.035, 'LİMON', '#1f5a80', sq=0.9, leaves=8)


def cabbage(b, x, y, z, r, m):
    """Lettuce or cabbage: a ball in curled outer leaves."""
    spheroid(b, x, y, z + r * 0.3, r * 0.74, m, 7, 2, 0.95)
    for i in range(7):
        a = TAU * i / 7 + b.r.uniform(-.2, .2); c, q = math.cos(a), math.sin(a); rn = float(b.r.random()); P0 = [(0.35, -0.30, 0.30), (0.95, 0.05, 0.62), (1.22, 0.55, 0.60), (1.10, 0.85, 0.28)]; rows = [[(x + r * (c * o - q * w * sd), y + r * (q * o + c * w * sd), z + r * (h + (0.10 if sd == 0 else 0.0))) for sd in (-1, 0, 1)] for o, h, w in P0]
        skin(b, rows, m, uv=(1, 1), rnd=rn, flip=q > -0.35)                                                                            # near leaves show their outside, far ones the inside


def veg_stack(name='veg_stack', seed=44):
    """Market boxes with vegetables and price cards, 1.6 m wide."""
    b = B(name, seed); s = Set(); g, k, rd = P.plain('tub_green', '#2f6a42', 0.5, 0.4), P.plain('tub_black', '#26282c', 0.55, 0.4), P.plain('tub_red', '#a83226', 0.5, 0.4); lf = S.leaf('greens', '#4c7a22', '#9ab84a', soft=0.3); tubs = [(-0.80, -0.30, k, 0), (-0.80, -0.30, g, 1), (-0.27, 0.24, rd, 0), (0.28, 0.80, k, 0), (0.28, 0.80, g, 1), (0.28, 0.80, rd, 2)]
    for x0, x1, m, i in tubs: tub(b, x0 + 0.02, x1 - 0.02, -0.19 + 0.01 * i, 0.19 + 0.01 * i, 0.235 * i, 0.225, m)
    heap(b, -0.765, -0.335, -0.165, 0.18, 0.43, 0.036, [fr('tomato')], 0.05, 7, 3, 0.85); price(b, -0.42, -0.15, 0.545, ('DOMATES', '35 TL'), 'tomato', -8)
    for x, y in ((-0.17, -0.09), (-0.01, -0.10), (0.15, -0.08), (-0.10, 0.06), (0.07, 0.07)): cabbage(b, x, y, 0.185, 0.092, lf)
    price(b, 0.14, -0.17, 0.29, ('MARUL', '15 TL'), 'lettuce', 6); au, pe = fr('aubergine'), fr('pepper')
    for i in range(9):
        with b.at(x=0.335 + 0.052 * i, y=-0.02 + b.r.uniform(-.02, .02), z=0.690 + 0.020 * math.sin(i * 1.1) + 0.02, rot=90 + b.r.uniform(-8, 8), ry=90): turn(b, [(0.0, -0.115), (0.022, -0.105), (0.034, -0.05), (0.031, 0.02), (0.018, 0.075), (0.006, 0.092, pe), (0.004, 0.12, pe)], au, 6)
    price(b, 0.40, -0.17, 0.735, ('PATLICAN', '30 TL'), 'aubergine', 10); car = P.fruit('carrot', '#d9641a', '#ee8a2e', 0.5)
    for i in range(11): a = b.r.uniform(-12, 12); x = -0.72 + 0.036 * i; y = -0.33 - 0.03 * (i % 2); (lambda: None)()
    for i in range(6): x = -0.20 + 0.09 * i; y = -0.33 + 0.02 * (i % 2); b.tube([(x - 0.07, y, 0.018 + 0.0 * i), (x, y + 0.01, 0.022), (x + 0.07, y + 0.02, 0.014)], [0.005, 0.014, 0.017], car, 6, caps=True); [leaf_(b, (x + 0.07, y + 0.02, 0.018), (1, 0.3 * q, 0.35), 0.10, 0.022, lf) for q in (-1, 0, 1)]
    b.extras = dict(kind='prop'); return b


def chestnut_cart(name='chestnut_cart', seed=45):
    """Cart of the chestnut and corn seller: copper pan, glowing charcoal, lantern, 1.7 m."""
    b = B(name, seed); s = Set(); cop = P.shine('copper', '#b45f30', 0.28, 1.8, 0.5); bl = P.timber('cartblue', '#8a6a45', 0.4, 13, 0.0, '#2e6480', 0.40, rough=0.5); cr = P.timber('cartcream2', '#a07a50', 0.3, 9, 0.0, '#efe0bd', 0.35, rough=0.5); ye = P.timber('wheelyellow', '#8a6a45', 0.4, 14, 0.0, '#d89a2a', 0.45); x0, x1, y0, y1 = -0.70, 0.62, -0.32, 0.32
    for y in (y0 + 0.03, y1 - 0.03): beam(b, (-1.00, y, 0.52), (x1, y, 0.52), 0.045, 0.055, ye); beam(b, (-0.60, y, 0), (-0.60, y, 0.5), 0.045, 0.045, ye, (0, 1, 0))
    b.tube([(-0.97, y0 + 0.03, 0.545), (-0.97, y1 - 0.03, 0.545)], 0.017, s.oak, 7, caps=True); im = canvas(1024, 280, '#2e6480'); d = P_draw(im); d.rounded_rectangle([12, 12, 1011, 267], 20, outline='#e8c46a', width=6); write(im, 'KESTANE', (300, 98), 128, '#fbeecb', 'BarlowCondensed-800i', spacing=4, max_width=520); write(im, 'MISIR', (770, 98), 128, '#f2c545', 'BarlowCondensed-800i', spacing=4, max_width=380); d.line([(60, 172), (964, 172)], fill='#e8c46a', width=4); write(im, 'KÖZDE  •  SICAK SICAK  •  AFİYET OLSUN', (512, 216), 56, '#fbeecb', 'BarlowCondensed-600', spacing=3, max_width=900)
    m = P.printed('kestane_side', im, 0.25, 0.42, 0.4); b.quad((x0, y0, 0.555), (x1, y0, 0.555), (x1, y0, 0.86), (x0, y0, 0.86), m); b.box(x0, x1, y0, y1, 0.555, 0.86, bl, 'fut'); rbox(b, x0 - 0.03, x1 + 0.03, y0 - 0.03, y1 + 0.03, 0.86, 0.888, s.zinc, 0.006)
    # pan on a brazier
    em = P.plain('embers', '#e2521a', 0.9, 0.0, emit=5.0 if P.night() else 0.7, vary=0.5, scale=22); turn_at(b, -0.34, 0.0, 0.888, [(0.20, 0), (0.22, 0.03), (0.235, 0.055)], s.black, 18); turn_at(b, -0.34, 0, 0.888, [(0.215, 0.028), (0, 0.030)], em, 12); turn_at(b, -0.34, 0.0, 0.950, [(0.0, 0.0), (0.27, 0.0), (0.295, 0.012), (0.305, 0.045), (0.312, 0.050), (0.304, 0.052), (0.285, 0.016), (0.0, 0.010)], cop, 26)
    ch = P.fruit('chestnut', '#5b2a14', '#8a4a22', 0.35, vary=0.3, coat=0.2); cut = P.plain('chestcut', '#e2b872', 0.7, 0.2)
    for ring_, r in ((19, 0.243), (15, 0.188), (10, 0.132), (6, 0.078), (2, 0.025)):
        for i in range(ring_):
            a = TAU * i / ring_ + ring_; x, y = -0.34 + r * math.cos(a), r * math.sin(a)
            if y > 0.17 and ring_ > 12: continue
            spheroid(b, x, y, 0.978, 0.0245, ch, 5, 2, 0.75); b.quad((x - 0.012, y - 0.003, 0.9975), (x + 0.012, y - 0.003, 0.9975), (x + 0.012, y + 0.003, 0.9975), (x - 0.012, y + 0.003, 0.9975), cut) if i % 2 == 0 else None
    # grill with corn
    kern = corn(); b.box(0.06, 0.58, -0.24, 0.22, 0.888, 0.955, s.black, 'ut'); b.quad((0.08, -0.22, 0.915), (0.56, -0.22, 0.915), (0.56, 0.20, 0.915), (0.08, 0.20, 0.915), em)
    for i in range(9): b.tube([(0.085 + 0.058 * i, -0.24, 0.958), (0.085 + 0.058 * i, 0.22, 0.958)], 0.005, s.steel, 4)
    husk = S.leaf('husk', '#a9a052', '#d3cc86')
    for i in range(5):
        with b.at(x=0.32 + b.r.uniform(-.015, .015), y=-0.175 + 0.088 * i, z=0.988, rot=b.r.uniform(-7, 7), ry=90): turn(b, [(0.012, -0.12), (0.024, -0.10), (0.0265, -0.02), (0.024, 0.06), (0.012, 0.115), (0, 0.12)], kern, 9)
        for q in range(3): leaf_(b, (0.20, -0.175 + 0.088 * i, 0.985), (-1, 0.5 * (q - 1), 0.25 - 0.1 * q), 0.12, 0.030, husk)
    # paper cones, tongs, scales of brass, lantern on a pole, chimney
    pc = P.cloth('papercone', '#e9ddc0', '#b3261e', 'thin', 8, soft=0, hem=False)
    for x, y in ((-0.02, -0.24), (-0.02, -0.14)): turn_at(b, x, y, 0.888, [(0.010, 0), (0.040, 0.105), (0.036, 0.105), (0.012, 0.03)], pc, 8); [spheroid(b, x + 0.016 * math.cos(a), y + 0.016 * math.sin(a), 0.995, 0.020, ch, 5, 2, 0.8) for a in (0, 2.1, 4.2)]
    b.tube([(-0.50, -0.26, 0.90), (-0.28, -0.275, 0.905)], 0.006, s.brass, 5); b.tube([(-0.50, -0.25, 0.90), (-0.28, -0.262, 0.905)], 0.006, s.brass, 5); b.tube([(x0 + 0.03, y1 - 0.03, 0.88), (x0 + 0.03, y1 - 0.03, 1.95), (x0 + 0.10, y1 - 0.06, 2.03), (x0 + 0.22, y1 - 0.12, 2.02)], 0.013, s.black, 6); lantern(b, x0 + 0.22, y1 - 0.12, 1.52, s, s.black, 0.80, 6, 1.0); b.tube([(x0 + 0.22, y1 - 0.12, 1.96), (x0 + 0.22, y1 - 0.12, 2.02)], 0.005, s.black, 4)
    b.tube([(x1 - 0.05, y1 - 0.06, 0.88), (x1 - 0.05, y1 - 0.06, 1.55)], 0.045, s.zinc, 10); turn_at(b, x1 - 0.05, y1 - 0.06, 1.55, [(0.045, 0), (0.085, 0.03), (0.0, 0.10)], s.zinc, 10)
    for y in (y0 - 0.05, y1 + 0.05): spoked(b, 0.26, y, 0.31, 0.31, s, ye, P.shine('ironband', '#4b4a4a', 0.4, 4.0, 0.7, rust=0.5), 24, 12, 0.045, s.black, True)
    b.tube([(0.26, y0 - 0.05, 0.31), (0.26, y1 + 0.05, 0.31)], 0.016, s.black, 6)
    for y in (y0 + 0.03, y1 - 0.03): beam(b, (0.26, y, 0.31), (0.26, y, 0.50), 0.05, 0.05, ye, (0, 1, 0))
    if P.night(): b.light(-0.34, -0.02, 1.02, '#ff8a3a', 0.25, 0.10); b.light(0.32, -0.02, 1.03, '#ff8a3a', 0.20, 0.10)
    b.extras = dict(kind='prop'); return b


def corn():
    """Grilled corn: rows of kernels with charred spots. uv from turn()."""
    def f(q):
        u, v = q.uv[:, 0] * 12, q.uv[:, 1] / 0.0095; k = np.floor(u); fu = u - k; v = v + 0.5 * (k % 2); j = np.floor(v); fv = v - j; r = rand(k.astype(int) % 12, j.astype(int), seed=5); d = np.sqrt(np.clip(1 - ((fu - .5) / .48) ** 2, 0, 1)) * np.sqrt(np.clip(1 - ((fv - .5) / .48) ** 2, 0, 1)); c = mix(C('#d99a1e'), C('#f6cf4c'), r); c = sc(c, 0.35 + 0.75 * d); ch = step(q.fbm(26, 4, 0.6, 3) + 0.25 * np.clip(q.NG[:, 2], 0, 1), 0.62, 0.80); return dict(c=mix(c, C('#3a1c0c'), ch * 0.85), h=0.002 * d, paint=0.0, rough=0.4)
    return Mat('corn', f, avg='#d9a53a', rough=0.4, spec=0.4)


FLOWERS = dict(tulip_red=('#c21f1c', '#e2563a'), tulip_yellow=('#ecb21c', '#f7d24a'), rose_pink=('#e07f9a', '#f3b3c0'), rose_white=('#f1ebdc', '#fbf7ea'), daisy=('#f6f3e8', '#ffffff'), gerbera=('#e2581c', '#f08a2c'), lilac=('#8a63b0', '#b392d0'), corn=('#3a5cb0', '#6a86d0'), rose_red=('#9c1424', '#c42c3a'), carn=('#e23f6a', '#f07a96'))


def bloom(b, x, y, z, r, kind, d=(0, -0.3, 1)):
    """One flower head: 'tulip' cup, 'daisy' star with a yellow heart, everything else a full ball of petals."""
    a, c = FLOWERS[kind]; m = P.fruit('fl_' + kind, a, c, 0.75, vary=0.16); m.soft = 0.3; rn = float(b.r.random()); M, _ = P.frame((x, y, z), (x + d[0], y + d[1], z + d[2]), (0, 1, 0)); R = np.eye(4); R[:3, 0], R[:3, 1], R[:3, 2] = (0, 1, 0), (0, 0, 1), (1, 0, 0); M = M @ R
    with b.at(m=M):
        if kind.startswith('tulip'): turn(b, [(r * 0.30, -r * 0.7), (r * 0.76, -r * 0.05), (r * 0.52, r * 0.95), (0.0, r * 0.70)], m, 6)
        elif kind in ('daisy', 'gerbera'):
            for i in range(8): t = TAU * i / 8; e = 0.30; b.face([(0, 0, 0), (r * 1.25 * math.cos(t - e), r * 1.25 * math.sin(t - e), r * 0.22), (r * 1.42 * math.cos(t), r * 1.42 * math.sin(t), r * 0.16), (r * 1.25 * math.cos(t + e), r * 1.25 * math.sin(t + e), r * 0.22)], m, [(0.5, 0)] * 4, rn)
            turn(b, [(r * 0.44, r * 0.06), (0, r * 0.32)], P.plain('flowerheart', '#d99a1c', 0.8, 0.2), 6)
        else: turn(b, [(r * 0.45, -r * 0.6), (r * 1.0, r * 0.05), (r * 0.62, r * 0.58), (0, r * 0.62)], m, 6)


def bouquet(b, x, y, z, R, h, kinds, n, r, lf, lean=(0, -0.12)):
    """Cut flowers in a bucket: leaves below, a dome of blossoms above."""
    for i in range(11): a = TAU * i / 11 + b.r.uniform(-.2, .2); leaf_(b, (x + R * 0.5 * math.cos(a), y + R * 0.5 * math.sin(a), z), (math.cos(a) * 0.9 + lean[0], math.sin(a) * 0.9 + lean[1], 1.2), h * b.r.uniform(0.75, 1.05), R * 0.62, lf, 0.4)
    for i in range(n):
        q = (i + 0.5) / n; t = i * 2.39996; e = math.sqrt(q); dx, dy = e * math.cos(t), e * math.sin(t); bloom(b, x + dx * R * 1.25 + lean[0] * h * 0.4, y + dy * R * 1.25 + lean[1] * h * 0.4, z + h * (1.02 - 0.38 * q) + b.r.uniform(-.012, .012), r * b.r.uniform(0.9, 1.12), kinds[int(b.r.integers(len(kinds)))], (dx * 0.8, dy * 0.8 - 0.25, 1.0 - 0.4 * q))


def bucket(b, x, y, z, r, h, m, n=11): turn_at(b, x, y, z, [(r * 0.78, 0), (r * 0.98, h * 0.93), (r * 1.06, h * 0.93), (r * 1.06, h), (r * 0.90, h * 0.82)], m, n)


def flower_stand(name='flower_stand', seed=46):
    """Three steps full of cut flowers in buckets, 1.7 m wide."""
    b = B(name, seed); s = Set(); gr = P.timber('standgreen', '#8a6a45', 0.35, 15, 0.0, '#3d6b52', 0.45); lf = S.leaf('cutleaf', '#3f6a24', '#86a845', soft=0.35); bu = [s.zinc, P.plain('bucket_blue', '#2f6a94', 0.45, 0.4), P.plain('bucket_dark', '#2a2d31', 0.5, 0.4)]
    for y0, z in ((-0.46, 0.12), (-0.16, 0.36), (0.14, 0.62)):
        for i in range(3): rbox(b, -0.85, 0.85, y0 + 0.098 * i, y0 + 0.098 * i + 0.090, z - 0.022, z, gr, 0.004)
        for x in (-0.80, 0.0, 0.80): rbox(b, x - 0.022, x + 0.022, y0 + 0.005, y0 + 0.045, 0, z - 0.022, gr, 0.004, 'ut', 'z')
        rbox(b, -0.84, 0.84, y0 + 0.004, y0 + 0.018, z - 0.085, z - 0.022, gr, 0.003)
    sets = [(-0.63, -0.32, 0.12, ['tulip_red', 'tulip_yellow'], 10, 0.032), (-0.21, -0.32, 0.12, ['daisy'], 10, 0.029), (0.22, -0.32, 0.12, ['rose_pink', 'rose_white'], 10, 0.036), (0.63, -0.32, 0.12, ['gerbera'], 8, 0.036), (-0.42, -0.02, 0.36, ['rose_red'], 9, 0.037), (0.02, -0.02, 0.36, ['corn', 'daisy'], 11, 0.028), (0.45, -0.02, 0.36, ['carn', 'rose_white'], 10, 0.035), (-0.62, 0.28, 0.62, ['lilac'], 10, 0.035), (-0.17, 0.28, 0.62, ['tulip_yellow'], 9, 0.034), (0.28, 0.28, 0.62, ['rose_white', 'rose_pink'], 9, 0.037), (0.66, 0.28, 0.62, ['tulip_red'], 9, 0.033)]
    for i, (x, y, z, k, n, r) in enumerate(sets): bucket(b, x, y, z, 0.105, 0.20, bu[i % 3]); bouquet(b, x, y, z + 0.15, 0.115, 0.27, k, n, r, lf)
    im = canvas(520, 190, '#2b2d2a'); d = P_draw(im); d.rectangle([8, 8, 511, 181], outline='#b08a54', width=12); write(im, 'ÇİÇEKLER', (260, 72), 96, '#f3efe2', 'BarlowCondensed-700i', spacing=4, max_width=470); write(im, 'demeti 50 TL', (260, 142), 52, '#f2c545', 'BarlowCondensed-600', max_width=440); m = P.printed('flowersign', im, 0.2, 0.8)
    with b.at(x=0.0, y=0.45, z=1.02): b.box(-0.24, -0.215, 0.0, 0.02, -0.50, 0.02, gr); b.box(0.215, 0.24, 0.0, 0.02, -0.50, 0.02, gr); P.plate(b, -0.33, 0.33, 0.0, 0.24, -0.006, m, 0.015, gr)
    b.extras = dict(kind='prop'); return b


def book_boxes(name='book_boxes', seed=47):
    """Second-hand books: two boxes on trestles, one on the ground, 1.7 m wide."""
    b = B(name, seed); s = Set(); pal = ['#8a2a24', '#23415c', '#c9b27c', '#3c5a3a', '#c98a2a', '#5a3a2a', '#dccfae', '#2c2d33', '#a8552a', '#4f7386', '#9c2f2a', '#713a52', '#2f6a5c', '#1f3350']; cov = S.Mat('bookcloth', _bookcloth(pal), avg='#8a7358', rough=0.7, spec=0.3); pg = P.plain('pages', '#e2d5b4', 0.9, 0.1, vary=0.15, grain=0.3)
    for x in (-0.76, -0.04, 0.04, 0.76):
        for sg in (-1, 1): beam(b, (x, sg * 0.26, 0), (x, sg * 0.03, 0.70), 0.035, 0.030, s.old, (1, 0, 0))
        beam(b, (x, -0.17, 0.26), (x, 0.17, 0.26), 0.025, 0.035, s.old)
    for i in range(4): rbox(b, -0.86, 0.86, -0.30 + 0.151 * i, -0.30 + 0.151 * i + 0.145, 0.70, 0.722, s.old, 0.005)

    def row(x0, x1, y0, z, h0, tilt=0.0, dep=0.15):
        x = x0
        while x < x1 - 0.012: t = float(b.r.uniform(0.014, 0.038)); hh = h0 * float(b.r.uniform(0.82, 1.08)); dd = dep * float(b.r.uniform(0.9, 1.05)); rn = float(b.r.random()); (lambda X: book(b, X, y0 + float(b.r.uniform(0, 0.012)), z, t, dd, hh, cov, pg, rn))(x); x += t + 0.0008
    def box(x0, x1, y0, y1, z, h): crate(b, x0, x1, y0, y1, z, h, s.crate, True, 0.012, 2)
    box(-0.80, -0.03, -0.25, 0.02, 0.722, 0.13); row(-0.785, -0.045, -0.235, 0.735, 0.205); box(0.05, 0.80, -0.25, 0.02, 0.722, 0.13); row(0.065, 0.785, -0.235, 0.735, 0.19); box(-0.72, 0.70, 0.05, 0.28, 0.722, 0.17); row(-0.70, 0.68, 0.065, 0.80, 0.215); box(-0.56, 0.10, -0.42, -0.14, 0.0, 0.15); row(-0.54, 0.085, -0.40, 0.012, 0.20)
    z = 0.0                                                                    # stack on the ground
    for i in range(8):
        w, d, t = b.r.uniform(.19, .25), b.r.uniform(.14, .18), b.r.uniform(.018, .040)
        with b.at(x=0.42 + b.r.uniform(-.012, .012), y=-0.30, z=z, rot=b.r.uniform(-9, 9)): lying(b, w, d, t, cov, pg, float(b.r.random()))
        z += t + 0.001
    im = canvas(460, 170, '#7a4a2a'); write(im, 'KİTAP', (230, 62), 92, '#f6e9c6', 'BarlowCondensed-700', spacing=12, max_width=420); write(im, 'HEPSİ 20 TL', (230, 130), 52, '#f2c545', 'BarlowCondensed-600', spacing=3, max_width=400); m = P.printed('booksign', im, 0.3, 0.7); rbox(b, 0.17, 0.75, -0.315, -0.302, 0.50, 0.715, s.old, 0.003); b.quad((0.18, -0.3165, 0.51), (0.74, -0.3165, 0.51), (0.74, -0.3165, 0.705), (0.18, -0.3165, 0.705), m); b.extras = dict(kind='prop'); return b


def _bookcloth(pal):
    P0 = np.array([C(c) for c in pal]); G = np.array([C('#e6c870'), C('#f3ead2'), C('#2a2422')])

    def f(q):
        r = q.rnd; k = (r * len(P0) * 0.999).astype(int); r2 = rand((r * 99991).astype(int), seed=3); c = P0[k]; v = q.uv[:, 1]; u = q.uv[:, 0]; sp = q.uv[:, 0] < 1.5; g = G[(r2 * 2.99).astype(int)]; band = ((np.abs(v - 0.12) < 0.012) | (np.abs(v - 0.88) < 0.012) | ((np.abs(v - 0.62 - 0.12 * r2) < 0.16) & (np.abs(u - .5) < 0.32) & (np.sin(v * 170 + r * 40) > 0.1) & (q.fbm((90, 90, 30), 2, 0.5, 4) > 0.46))) & sp
        c = np.where((band & (r2 < 0.6))[:, None], g, c); n = q.fbm(30, 4, 0.6, 2); c = sc(c, 0.72 + 0.5 * n); c = mix(c, C('#d9c9a4'), q.edge * 0.10); return dict(c=sc(c, 1 - 0.4 * step(q.ao, 0.1, 0.8)), h=n * 0.0004, paint=0.0, rough=0.65)
    return f


def book(b, x, y, z, t, d, h, cov, pg, rn):
    """Standing book, spine to the street."""
    c = min(t * 0.3, 0.005); A = [(x, y + d), (x, y + c), (x + c, y), (x + t - c, y), (x + t, y + c), (x + t, y + d)]
    for i, (p, q) in enumerate(zip(A[:-1], A[1:])): sp = i in (1, 2, 3); b.face([(*p, z), (*q, z), (*q, z + h), (*p, z + h)], cov, [(0.1, 0), (0.9, 0), (0.9, 1), (0.1, 1)] if sp else [(2, 0), (3, 0), (3, 1), (2, 1)], rn)
    b.face([(p[0], p[1], z + h) for p in ((x, y + c), (x + t, y + c), (x + t, y + d), (x, y + d))], cov, None, rn); b.quad((x + 0.002, y + 0.008, z + h + 0.0005), (x + t - 0.002, y + 0.008, z + h + 0.0005), (x + t - 0.002, y + d, z + h + 0.0005), (x + 0.002, y + d, z + h + 0.0005), pg)


def lying(b, w, d, t, cov, pg, rn):
    b.box(-w / 2 + 0.004, w / 2 - 0.004, -d / 2 + 0.003, d / 2, 0.002, t - 0.002, pg)
    for z0, z1 in ((0, 0.003), (t - 0.003, t)): [b.face(q, cov, [(2, 0), (3, 0), (3, 1), (2, 1)], rn) for q in (((-w / 2, -d / 2, z0), (w / 2, -d / 2, z0), (w / 2, -d / 2, z1), (-w / 2, -d / 2, z1)), ((-w / 2, d / 2, z0), (-w / 2, -d / 2, z0), (-w / 2, -d / 2, z1), (-w / 2, d / 2, z1)), ((-w / 2, -d / 2, z1), (w / 2, -d / 2, z1), (w / 2, d / 2, z1), (-w / 2, d / 2, z1)))]


# ---------------------------------------------------------------------------------------------------- signs and boards
def post(b, s, h, r=0.030, m=None, x=0, y=0, foot=True):
    b.tube([(x, y, 0.0), (x, y, h)], r, m or s.zinc, 10); turn_at(b, x, y, h, [(r, 0), (r * 1.1, 0.0), (r * 1.1, 0.010), (r * 0.6, 0.022), (0, 0.026)], m or s.zinc, 10)
    if foot: turn_at(b, x, y, 0, [(0.085, 0), (0.085, 0.014), (0.045, 0.020), (0.040, 0.060), (r, 0.066)], m or s.zinc, 12)


def arrow_plate(b, z, L, h, right, text, col, s, name, y=-0.052, fg='#fdf8ea', icon=None, tilt=0, x=0.0):
    """Pointed direction board on a post."""
    W = int(L / h * 150); im = canvas(W, 150, col); d = P_draw(im); tip = 60; pts = [(9, 9), (W - tip, 9), (W - 11, 75), (W - tip, 141), (9, 141)]; pts = pts if right else [(W - x_, y_) for x_, y_ in pts]; d.line(pts + [pts[0]], fill=fg, width=6); ix = 78 if right else W - 78; tx = (W + (90 if icon else -30)) / 2 if right else (W - (90 if icon else -30)) / 2
    if icon: glyph(im, icon, (ix - 46, 28, ix + 46, 122), fg, 7)
    write(im, text, (tx, 79), 92, fg, 'BarlowCondensed-700', spacing=3, max_width=W - (250 if icon else 150)); m = P.printed('arrow_' + name, im, 0.22, 0.42, 0.3); x0, x1 = (-0.18, L - 0.18) if right else (0.18 - L, 0.18); t = 60 / 150 * h; q = [(x0, 0), (x1 - t, 0), (x1, h / 2), (x1 - t, h), (x0, h)] if right else [(x0, h / 2), (x0 + t, 0), (x1, 0), (x1, h), (x0 + t, h)]
    with b.at(x=x, z=z, ry=tilt):
        b.face([(a, y, c) for a, c in q], m, [((a - x0) / (x1 - x0), c / h) for a, c in q])
        for a, c in zip(q, q[1:] + q[:1]): b.quad((c[0], y, c[1]), (a[0], y, a[1]), (a[0], y + 0.018, a[1]), (c[0], y + 0.018, c[1]), s.white)


def sign_direction(name='sign_direction', seed=48):
    """Wooden finger post, 2.9 m, with four boards."""
    b = B(name, seed); s = Set(); g = P.timber('postgreen', '#8a6a45', 0.35, 16, 0.0, '#2f4d44', 0.35); beam(b, (0, 0, 0), (0, 0, 2.78), 0.09, 0.09, g, (0, 1, 0), 0.010); turn_at(b, 0, 0, 2.775, [(0.065, 0), (0.065, 0.02), (0.030, 0.035), (0.045, 0.07), (0.030, 0.105), (0, 0.115)], g, 10); S_ = S.stone('kerbstone', 'smooth', ('#a8a196', '#8d867b'), seed=4); turn(b, [(0.17, 0), (0.16, 0.10), (0.12, 0.13), (0, 0.13)], S_, 9)
    arrow_plate(b, 2.42, 0.98, 0.21, True, 'SAHİL', '#1f5a80', s, 'sahil', icon='ferry'); arrow_plate(b, 2.16, 0.90, 0.21, False, 'TEPE', '#7a3a24', s, 'tepe', icon='mountain', tilt=2); arrow_plate(b, 1.90, 1.06, 0.21, True, 'ÇAY BAHÇESİ', '#3d6b3a', s, 'cay', icon='tea', tilt=-1.5); arrow_plate(b, 1.64, 0.92, 0.21, False, 'PARKUR', '#c4361f', s, 'parkur', icon='bike')
    b.extras = dict(kind='prop'); return b


def sign_stop(name='sign_stop', seed=49):
    """Road signs on one post: the red octagon (DUR) and below it a blue arrow."""
    b = B(name, seed); s = Set(); post(b, s, 2.62); k = 700; im = canvas(k, k, '#c3231d'); d = P_draw(im); c = k / 2; oc = lambda r: [(c + r * math.cos(math.radians(22.5 + 45 * i)), c + r * math.sin(math.radians(22.5 + 45 * i))) for i in range(8)]; d.polygon(oc(c * 1.075), fill='#f4f1e8'); d.polygon(oc(c * 1.005), fill='#c3231d'); write(im, 'DUR', (c, c + 14), 330, '#f7f4ec', 'BarlowCondensed-700', spacing=12, max_width=560); m = P.printed('sign_dur', im, 0.22, 0.40, 0.3); R = 0.34; z = 2.22; q = [(R / math.cos(math.pi / 8) * math.cos(math.radians(22.5 + 45 * i)), R / math.cos(math.pi / 8) * math.sin(math.radians(22.5 + 45 * i))) for i in range(8)]
    b.face([(x, -0.046, z + v) for x, v in q], m, [(0.5 + x / R / 2, 0.5 + v / R / 2) for x, v in q]); [b.quad((e[0], -0.046, z + e[1]), (a[0], -0.046, z + a[1]), (a[0], -0.030, z + a[1]), (e[0], -0.030, z + e[1]), s.zinc) for a, e in zip(q, q[1:] + q[:1])]
    im = canvas(400, 400, '#1c4f8c'); d = P_draw(im); d.ellipse([6, 6, 393, 393], fill='#f4f1e8'); d.ellipse([20, 20, 379, 379], fill='#1c4f8c'); d.polygon([(66, 176), (220, 176), (220, 106), (338, 200), (220, 294), (220, 224), (66, 224)], fill='#f7f4ec'); m = P.printed('sign_arrow', im, 0.2, 0.40, 0.3); rr = 0.20; z = 1.62; n = 20; q = [(rr * math.cos(TAU * i / n), rr * math.sin(TAU * i / n)) for i in range(n)]; b.face([(x, -0.044, z + v) for x, v in q], m, [(0.5 + x / rr / 2, 0.5 + v / rr / 2) for x, v in q]); [b.quad((e[0], -0.044, z + e[1]), (a[0], -0.044, z + a[1]), (a[0], -0.030, z + a[1]), (e[0], -0.030, z + e[1]), s.zinc) for a, e in zip(q, q[1:] + q[:1])]
    for z in (2.40, 2.04, 1.68, 1.55): turn_at(b, 0, 0, z, [(0.036, 0), (0.036, 0.03)], s.steel, 10)
    st = canvas(180, 180, '#f3efe2'); glyph(st, 'cat', (30, 24, 150, 168), '#23252b'); turn_strip(b, 0.0312, 1.18, 1.28, -130, -50, P.printed('sticker_cat', st, 0.35, 0.5)); b.extras = dict(kind='prop'); return b


def street_plate(name='street_plate', seed=50):
    """Blue enamel plates for a house wall: street name and house number. Fixed at the origin."""
    b = B(name, seed); im = canvas(900, 300, '#17427a'); d = P_draw(im); d.rounded_rectangle([14, 14, 885, 285], 34, outline='#f4f1e6', width=9); write(im, 'YOKUŞBAŞI', (450, 112), 150, '#f8f5ea', 'BarlowCondensed-700', spacing=10, max_width=800); write(im, 'SOKAĞI', (450, 220), 84, '#f8f5ea', 'BarlowCondensed-600', spacing=16, max_width=700); m = enamel('streetname', im); nm = canvas(300, 300, '#17427a'); d = P_draw(nm); d.rounded_rectangle([14, 14, 285, 285], 34, outline='#f4f1e6', width=9); write(nm, '26', (150, 158), 210, '#f8f5ea', 'BarlowCondensed-700', spacing=4, max_width=220); m2 = enamel('housenumber', nm); e = P.plain('enamel_edge', '#123463', 0.25, 0.5, 0.8)
    for x0, x1, z0, z1, mm in ((-0.42, 0.24, -0.11, 0.11, m), (0.30, 0.52, -0.11, 0.11, m2)):
        q = rrect(x0, x1, z0, z1, 0.028, 3); cx, cz = (x0 + x1) / 2, (z0 + z1) / 2; inner = P.offset(q, -0.016); rows = [[(p[0], -0.004, p[1]) for p in q], [(p[0], -0.012, p[1]) for p in P.offset(q, -0.004)], [(p[0], -0.017, p[1]) for p in inner]]; n = len(q); sid = b._sid(); U = lambda p: ((p[0] - x0) / (x1 - x0), (p[2] - z0) / (z1 - z0))
        for a, c in zip(rows[:-1], rows[1:]):
            for i in range(n): j = (i + 1) % n; f = (a[i], a[j], c[j], c[i]); b.face(f, mm, [U(p) for p in f], 0.5, False, sid)
        b.face(rows[-1], mm, [U(p) for p in rows[-1]], 0.5, False, sid); [b.quad((q[j][0], -0.004, q[j][1]), (q[i][0], -0.004, q[i][1]), (q[i][0], 0.0, q[i][1]), (q[j][0], 0.0, q[j][1]), e) for i, j in ((i, (i + 1) % n) for i in range(n))]
        for x in (x0 + 0.035, x1 - 0.035):
            with b.at(x=x, y=-0.017, z=cz, rx=90): turn(b, [(0.008, 0), (0.006, 0.004), (0, 0.005)], P.shine('screw', '#7a7468', 0.35, 5, 0.6), 7)
    b.extras = dict(kind='wall'); return b


def enamel(name, im):
    """Fired enamel: glossy, with chips where the sheet metal rusts."""
    a = P.art(im)
    def f(q): t = S.sample(a, q.uv[:, 0], q.uv[:, 1], False, 1.5); c = t[:, :3]; n = q.fbm(16, 5, 0.65, 3); e = np.minimum(np.minimum(q.uv[:, 0], 1 - q.uv[:, 0]) * 2, np.minimum(q.uv[:, 1], 1 - q.uv[:, 1])); k = step(n + step(e, 0.10, 0.0) * 0.14, 0.76, 0.79); c = mix(c, C('#2a1710'), step(n + step(e, 0.10, 0.0) * 0.14, 0.745, 0.765)); c = mix(c, C('#8a4a24'), k * step(n, 0.70, 0.9)); return dict(c=c, h=-0.001 * k, paint=0.0, rough=0.12 + 0.7 * k)
    return Mat(name, f, avg=a[..., :3].reshape(-1, 3).mean(0), rough=0.12, spec=0.6, coat=1.0)


def poster(kind):
    """Pictures for the notice board and walls."""
    im = canvas(420, 594, '#efe6d0'); d = P_draw(im)
    if kind == 'race':
        d.rectangle([0, 0, 420, 594], fill='#e3572a'); [d.polygon([(0, 594 - i * 74), (420, 330 - i * 74), (420, 366 - i * 74), (0, 630 - i * 74)], fill='#f2a62e' if i % 2 else '#c4361f') for i in range(9)]; d.polygon([(0, 594), (0, 440), (420, 230), (420, 594)], fill='#1f3340'); glyph(im, 'bike', (110, 236, 322, 420), '#fdf3dc', 13); write(im, 'DİK İNİŞ', (210, 74), 118, '#fdf3dc', 'BarlowCondensed-800i', max_width=390); write(im, 'ŞEHİR KUPASI', (210, 150), 60, '#1f3340', 'BarlowCondensed-700', max_width=370); write(im, '3 TEMMUZ • 14.00', (210, 480), 54, '#f2c545', 'BarlowCondensed-700', max_width=370); write(im, 'tepeden sahile', (210, 540), 48, '#fdf3dc', 'BarlowCondensed-600', max_width=360)
    elif kind == 'cat': write(im, 'KAYIP KEDİ', (210, 66), 92, '#23252b', 'BarlowCondensed-700', max_width=380); d.rectangle([60, 118, 360, 400], fill='#d9c7a0'); glyph(im, 'cat', (100, 130, 320, 400), '#b5703a'); write(im, 'ADI: PORTAKAL', (210, 446), 54, '#23252b', max_width=370); write(im, 'görenler fırına', (210, 500), 44, '#23252b', 'BarlowCondensed-600', max_width=360); write(im, 'haber versin', (210, 546), 44, '#23252b', 'BarlowCondensed-600', max_width=360)
    elif kind == 'concert': d.rectangle([0, 0, 420, 594], fill='#24305c'); d.ellipse([90, 120, 330, 360], fill='#e9b13a'); glyph(im, 'note', (140, 150, 280, 330), '#24305c', 16); write(im, 'YAZLIK', (210, 62), 100, '#f5ecd2', 'BarlowCondensed-700', spacing=8, max_width=380); write(im, 'KONSER', (210, 424), 104, '#f5ecd2', 'BarlowCondensed-700', spacing=8, max_width=380); write(im, 'ÇAY BAHÇESİ • 21.00', (210, 506), 48, '#e9b13a', max_width=370); d.line([(40, 552), (380, 552)], fill='#e9b13a', width=6)
    elif kind == 'market': d.rectangle([0, 0, 420, 594], fill='#3d7a5a'); glyph(im, 'tulip', (120, 150, 300, 400), '#f4d9c2'); write(im, 'ÇİÇEK', (210, 60), 104, '#f8f1da', 'BarlowCondensed-800i', max_width=380); write(im, 'PAZARI', (210, 460), 104, '#f8f1da', 'BarlowCondensed-800i', max_width=380); write(im, 'HER PAZAR', (210, 544), 56, '#f2c545', max_width=360)
    elif kind == 'ferry': d.rectangle([0, 0, 420, 594], fill='#e9dfc4'); d.rectangle([0, 330, 420, 594], fill='#2f7390'); d.ellipse([250, 90, 360, 200], fill='#e0762e'); glyph(im, 'ferry', (40, 180, 380, 420), '#1f3340'); write(im, 'VAPUR', (150, 66), 100, '#b3261e', 'BarlowCondensed-800i', max_width=280); write(im, 'YAZ TARİFESİ', (210, 480), 66, '#f5ecd2', max_width=380); write(im, 'her 20 dakikada bir', (210, 544), 42, '#f5ecd2', 'BarlowCondensed-600', max_width=370)
    else: d.rectangle([0, 0, 420, 594], fill='#f3efe4'); write(im, 'SATILIK', (210, 80), 110, '#b3261e', 'BarlowCondensed-700', max_width=380); write(im, 'BİSİKLET', (210, 180), 90, '#23252b', max_width=370); glyph(im, 'bike', (90, 230, 330, 430), '#23252b', 10); write(im, 'az kullanılmış', (210, 470), 52, '#23252b', 'BarlowCondensed-600', max_width=360); [d.rectangle([16 + 49 * i, 512, 58 + 49 * i, 590], outline='#77746d', width=3) for i in range(8)]
    return im


def notice_board(name='notice_board', seed=51):
    """Notice board with a small tiled roof and posters, 1.75 m wide, 2.35 m high."""
    b = B(name, seed); s = Set(); g = P.timber('boardframe', '#8a6a45', 0.35, 17, 0.0, '#2f5a4c', 0.40); bk = P.timber('boardback', '#b08a5c', 0.35, 18)
    for x in (-0.80, 0.80): beam(b, (x, 0, 0), (x, 0, 2.12), 0.08, 0.08, g, (0, 1, 0)); beam(b, (x, 0, 1.92), (x, -0.24, 2.10), 0.05, 0.05, g)
    for i in range(8): rbox(b, -0.76, 0.76, -0.012, 0.012, 0.86 + i * 0.137, 0.86 + i * 0.137 + 0.132, bk, 0.003)
    for z0, z1 in ((0.80, 0.865), (1.945, 2.01)): rbox(b, -0.80, 0.80, -0.045, 0.03, z0, z1, g, 0.008)
    for i, x in enumerate((-0.27, 0.27)): pass
    for k, x, z, r, w in (('race', -0.50, 1.40, 1.5, 0.42), ('concert', -0.05, 1.46, -2, 0.36), ('cat', 0.33, 1.52, 2.5, 0.28), ('market', 0.60, 1.30, -3, 0.28), ('sale', 0.28, 1.10, 4, 0.26), ('ferry', -0.10, 1.06, -4, 0.22)):
        h = w * 594 / 420; m = P.printed('poster_' + k, poster(k), 0.22, 0.75); y = -0.0165 - 0.0018 * b.r.random(); y -= 0.004 if k in ('cat', 'market') else 0; cu = float(b.r.uniform(0.010, 0.022))
        with b.at(x=x, y=y, z=z, ry=r): b.sheet(lambda u, v: (-w / 2 + w * u, -cu * max(0.0, abs(2 * u - 1) - 0.4) ** 2 * (1.5 - v) * (1 if u > 0.5 else 0.4) - 0.0015, -h / 2 + h * v), 5, 3, m)
        with b.at(x=x, y=y, z=z + h * 0.45, rx=90): turn(b, [(0.009, 0.002), (0.007, 0.006), (0, 0.008)], s.red, 6)
    im = canvas(900, 110, '#2f5a4c'); write(im, 'MAHALLE PANOSU', (450, 60), 84, '#f3e6c2', 'BarlowCondensed-700', spacing=10, max_width=820); rbox(b, -0.56, 0.56, -0.068, -0.044, 1.865, 1.995, g, 0.006); b.quad((-0.55, -0.0685, 1.871), (0.55, -0.0685, 1.871), (0.55, -0.0685, 1.989), (-0.55, -0.0685, 1.989), P.printed('boardtitle', im, 0.3, 0.6))
    rt = S.rooftiles('boardtiles', '#b5613f', 0.11, 0.16, 2)
    for sg in (-1, 1): a = math.degrees(math.atan2(0.17, 0.33)); (lambda: None)(); b.quad((-0.98, -0.33, 2.10), (0.98, -0.33, 2.10), (0.98, 0.0, 2.28), (-0.98, 0.0, 2.28), rt) if sg < 0 else b.quad((0.98, 0.33, 2.10), (-0.98, 0.33, 2.10), (-0.98, 0.0, 2.28), (0.98, 0.0, 2.28), rt)
    b.box(-0.96, 0.96, -0.315, 0.315, 2.075, 2.098, g, 't'); b.tube([(-0.99, 0, 2.285), (0.99, 0, 2.285)], 0.032, s.terra, 7, caps=True)
    for i in range(17): x = -0.935 + 0.1168 * i; b.tube([(x, -0.345, 2.104), (x, -0.30, 2.126)], 0.030, s.terra, 6, caps=True)
    for x in (-0.97, 0.955): b.face([(x, -0.32, 2.09), (x, 0.32, 2.09), (x, 0, 2.27)][::1 if x > 0 else -1], g)
    b.extras = dict(kind='prop'); return b
