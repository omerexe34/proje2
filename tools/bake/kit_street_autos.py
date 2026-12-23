"""Vehicles of the street kit: invented models without badges. They stand on z = 0, face to the LEFT (front end at -x, the end the camera
sees) and are seen from the street side (y < 0). Bodies are bent, rounded boxes (kit_street_parts.Shell) with exact window and wheel openings."""
import math
import numpy as np
import kit_street_parts as P
from kit_street_parts import Shell, beam, rbox, rrect, rpoly, sweep, turn, circle
from shape import B
import surf as S
from noise import step
from lettering import canvas, write


def lerp(a, b, t): return a + (b - a) * t
def curve(x, *pts):
    """Smooth height curve through (x, value) points."""
    X, Y = zip(*pts); x = min(max(x, X[0]), X[-1])
    for i in range(len(X) - 1):
        if x <= X[i + 1]: t = (x - X[i]) / (X[i + 1] - X[i]); m = lambda k: 0.0 if k in (0, len(X) - 1) and len(X) > 2 else (Y[k + 1] - Y[k - 1]) / (X[k + 1] - X[k - 1]) if 0 < k < len(X) - 1 else 0.0; h = X[i + 1] - X[i]; return (2 * t ** 3 - 3 * t * t + 1) * Y[i] + (t ** 3 - 2 * t * t + t) * h * m(i) + (3 * t * t - 2 * t ** 3) * Y[i + 1] + (t ** 3 - t * t) * h * m(i + 1)
    return Y[-1]
def smooth(x, a, b): t = min(max((x - a) / (b - a), 0.0), 1.0); return t * t * (3 - 2 * t)


class M:
    """Materials that all vehicles share."""
    def __init__(m, tag=''):
        m.chrome = P.shine('chrome'); m.dull = P.shine('dullchrome', '#54575a', 0.30, 6.0, 0.6, rust=0.25); m.seal = P.plain('seal', '#1b1c1f', 0.65, 0.3); m.black = P.plain('blackpart', '#1d1e21', 0.55, 0.4); m.under = P.plain('under', '#17161a', 0.95, 0.1, dirt=0.8); m.under.dens = 0.2; m.seal.dens = 0.7; m.black.dens = 0.8; m.tyre = P.rubber('tyre', tread=46); m.white = P.plain('whitepart', '#e8e4da', 0.35, 0.5, 0.6); m.steel = P.plain('rimsteel', '#b9bbba', 0.42, 0.6, dirt=0.7); m.lamp = P.lens('headlamp', '#e9eff2'); m.red = P.lens('taillamp', '#b3161a', dark=0.62); m.amber = P.lens('amberlamp', '#e07a18', dark=0.6); m.clear = P.lens('clearlamp', '#dfe4e2', dark=0.6); m.grey = P.plain('greypart', '#7b7d7e', 0.5, 0.4); m.heads = {}
    def head(m, r): return m.heads.setdefault(round(r, 3), P.headlamp(f'headlamp{round(r * 1000)}', r))


def tyre(b, r, w, mt, face=0.67, n=22, bulge=0.004): turn(b, [(r * face, -w * 0.98), (r * 0.93, -w), (r, -w * 0.86), (r, -w * 0.16), (r * 0.965, -0.008), (r * 0.86, bulge), (r * (face + 0.03), -0.004), (r * face, -0.014)], mt, n)


def rimdisc(name, color='#b9bbba', slots=10, r0=0.45, r1=0.56, r=0.29, chrome=None, face=0.67):
    """Pressed steel wheel: slots near the edge, dust in the dish. uv from turn(): v = metres along the profile."""
    base = P.C(color)

    def f(q):
        rad = np.hypot(q.uv[:, 1] * 0 + 1, 0); n = q.fbm(9, 4, 0.6, 2); c = P.sc(np.broadcast_to(base, (q.n, 3)), 0.86 + 0.25 * n); a = (q.uv[:, 0] * slots) % 1; k = step(np.abs(a - 0.5), 0.27, 0.20) * step(np.abs(q.uv[:, 1] - r0), r1, r1 * 0.75) if slots else np.zeros(q.n); c = P.mix(c, P.C('#121214'), k); d = np.clip(q.ao * 0.8 + step(n, 0.55, 0.75) * 0.4, 0, 1) * 0.6; c = P.mix(c, P.C('#6e604c') * 0.8, d); del rad; return dict(c=c, h=-0.004 * k, paint=0.0, rough=0.42 + 0.4 * d)
    return S.Mat(name, f, avg=base * 0.8, rough=0.42, spec=0.6)


def wheel(b, x, y, r, w, m, style='cap', steer=0.0, rim=None, n=22, side=-1):
    """Wheel with its outer face at y. style: 'cap' (steel with chrome hub cap), 'steel' (bare truck wheel), 'alloy' (spokes)."""
    f = 0.66 if style != 'small' else 0.58
    with b.at(x=x, y=y, z=r, rot=steer + (0 if side < 0 else 180)), b.at(rx=90):
        tyre(b, r, w, m.tyre, f, n); rm = rim or m.steel
        if style == 'cap': turn(b, [(r * f, -0.014), (r * (f - 0.02), -0.002, m.chrome), (r * (f - 0.06), -0.010, m.chrome), (r * 0.49, -0.034), (r * 0.40, -0.022)], rm, n); turn(b, [(r * 0.41, -0.022), (r * 0.33, 0.002), (r * 0.17, 0.012), (0, 0.018)], m.chrome, 16)
        elif style == 'steel':
            turn(b, [(r * f, -0.014), (r * (f - 0.03), -0.004), (r * (f - 0.06), -0.012), (r * (f - 0.12), -0.055), (r * 0.40, -0.062), (r * 0.30, -0.036), (r * 0.20, -0.030)], rm, n); turn(b, [(r * 0.20, -0.030), (r * 0.19, 0.012), (r * 0.14, 0.026), (0, 0.030)], m.grey, 12)
            for i in range(5): a = 2 * math.pi * i / 5 + 0.3; turn_at(b, r * 0.27 * math.cos(a), r * 0.27 * math.sin(a), -0.034, [(0.012, 0), (0.012, 0.014), (0, 0.016)], m.dull, 6)
        elif style == 'alloy':
            turn(b, [(r * f, -0.014), (r * (f - 0.025), -0.002), (r * (f - 0.06), -0.010), (r * (f - 0.08), -0.070)], rm, n); turn(b, [(r * (f - 0.08), -0.070), (0, -0.072)], m.under, n); k = 8
            for i in range(k):
                a = 2 * math.pi * i / k; c, s = math.cos(a), math.sin(a); p = lambda u, v, h: (u * c - v * s, u * s + v * c, h); ro, ri, wo, wi = r * (f - 0.05), r * 0.14, r * 0.085, r * 0.065
                b.face([p(ri, -wi, -0.012), p(ro, -wo, -0.012), p(ro, wo, -0.012), p(ri, wi, -0.012)], rm); b.face([p(ro, -wo, -0.012), p(ri, -wi, -0.012), p(ri, -wi * 1.2, -0.045), p(ro, -wo * 1.2, -0.045)], rm); b.face([p(ri, wi, -0.012), p(ro, wo, -0.012), p(ro, wo * 1.2, -0.045), p(ri, wi * 1.2, -0.045)], rm)
            turn(b, [(r * 0.20, -0.014), (r * 0.18, -0.002), (r * 0.08, 0.002), (0, 0.004)], rm, 12)


def turn_at(b, x, y, z, prof, mat, n=8):
    with b.at(x=x, y=y, z=z): turn(b, prof, mat, n)


def round_lamp(b, M4, r, m, glass, depth=0.05, bezel=None, n=16):
    """Round lamp on a body: chrome bezel and a domed glass."""
    glass = m.head(r) if glass is m.lamp else glass
    with b.at(m=M4), b.at(rx=90): turn(b, [(r * 1.22, -0.004), (r * 1.20, 0.014), (r * 1.08, 0.022), (r, 0.012)], bezel or m.chrome, n); turn(b, [(r, 0.012), (r * 0.72, 0.026), (r * 0.38, 0.035), (0, 0.038)], glass, n)


def arch(cx, cz, r, z0, n=11, flat=None):
    """Wheel opening: the line from left to right and the hole polygon (it reaches below the lower edge). flat: height at which it is cut off."""
    a = math.asin(max(-1, min(1, (z0 - cz) / r))); t = np.linspace(math.pi - a, a, n); L = np.column_stack([cx + r * np.cos(t), np.minimum(cz + r * np.sin(t), flat or 9)]); L[0, 1] = L[-1, 1] = z0; return L, np.concatenate([L, [(L[-1, 0], z0 - .1), (L[0, 0], z0 - .1)]])


def arches(b, sh, faces, m, body, lip=0.012, deep=0.26):
    for L in faces: sh.ring('f', L[::-1], [(0.030, 0.0), (0.024, lip), (0.004, lip), (0.0, 0.0)], body, False); sh.ring('f', L[::-1], [(0.0, 0.001), (0.0, -deep)], m.under, False); b.face([sh.pt('f', x, z, -deep + 0.004) for x, z in L[::-1]], m.under, None, 0.5)      # … and its inner end: no view through the car above the tyre


def plate_(b, M4, m, w=0.46, h=0.10):
    im = canvas(368, 80, '#f3f1ea'); write(im, 'DİK İNİŞ', (184, 42), 62, '#23252b', spacing=5); t = P.printed('numberplate', im, 0.25, 0.4)
    with b.at(m=M4): P.plate(b, -w / 2, w / 2, -h / 2, h / 2, -0.022, t, 0.018, m.black)


def bar(b, sh, f, pts, w, h, mat, lo=0.0):
    """Trim that follows the body along flat points: w wide, h proud."""
    sh.ring(f, pts, [(w / 2, lo), (w * 0.22, h), (-w * 0.22, h), (-w / 2, lo)], mat, False)


def handle(b, sh, f, a, c, m, w=0.13):
    with b.at(m=sh.mat(f, a, c)): rbox(b, -w / 2, w / 2, -0.030, -0.016, -0.009, 0.011, m, 0.005, 'b'); rbox(b, -w / 2, -w / 2 + 0.022, -0.018, 0.004, -0.010, 0.012, m, 0.003, 'b'); rbox(b, w / 2 - 0.034, w / 2, -0.020, 0.004, -0.013, 0.015, m, 0.004, 'b')


def floor(b, x0, x1, y, z, m, w=None, over=0.12, dip=0.0, rise=0.05):
    """Dark floor behind the wheel arches, and the underside for the mirror and the valley. w: half its width; dip: lower between the ends;
    rise: the ends follow the skirt upwards."""
    b.quad((x0, -y, z), (x1, -y, z), (x1, y, z), (x0, y, z), m.under); w = w or y + 0.20; z -= 0.012; L = [(x0 - over, z + rise, w * 0.84), (x0 + 0.3, z - dip, w), (x1 - 0.3, z - dip, w), (x1 + over, z + rise, w * 0.84)] if rise else [(x0 - over, z, w), (x1 + over, z, w)]
    for (a, c, u), (e, d, v) in zip(L[:-1], L[1:]): b.quad((a, u, c), (e, v, d), (e, -v, d), (a, -u, c), m.under, 0.5); c += 0.004; d += 0.004; b.quad((a, -u, c), (e, -v, d), (e, v, d), (a, u, c), m.under, 0.5)


# ---------------------------------------------------------------------------------------------------- saloon and taxi
def saloon(name='car_saloon', taxi=False, seed=21):
    """Small family saloon of the early seventies, 4.05 m: round headlamps in a chrome grille, thin pillars, roof rack with a trunk and a rolled rug.
    The taxi is the same car in yellow with a chequered band and a lamp on the roof."""
    b = B(name, seed); m = M(); r = 0.285; xf, xr = -1.27, 1.19; L = 2.0; W = 0.80; zb = 0.90

    def tub(x, y, z):
        e = smooth(abs(x), 1.45, 2.0); s = 1 if x > 0 else -1; top = curve(x, (-2.0, 0.785), (-1.3, 0.865), (-0.8, 0.905), (0.3, 0.905), (1.2, 0.895), (2.0, 0.850)); side = curve(z, (0.24, 0.925), (0.42, 0.985), (0.62, 1.0), (0.76, 0.985), (0.90, 0.945)); y2 = y * side * (1 - 0.050 * abs(x / L) ** 3.5); lean = (z - 0.24) * (0.05 if x < 0 else -0.02) * e
        z2 = z if z < 0.5 else 0.5 + (z - 0.5) * (top - 0.5) / (zb - 0.5); z2 += 0.022 * (1 - (y / W) ** 2) * smooth(z, 0.80, 0.90) + 0.05 * e * (1 - smooth(z, 0.24, 0.42)); return (x + s * e * 0.055 * (1 - (y / W) ** 2) + lean, y2, z2)
    fa, ha = arch(xf, 0.30, 0.335, 0.24); ra, hr = arch(xr, 0.30, 0.335, 0.24, flat=0.585); d0, d1, d2 = -0.72, 0.17, 0.90
    lines = dict(f=[[(d0, 0.95), (d0 + 0.01, 0.60), (d0 + 0.05, 0.33), (d1, 0.33), (d1, 0.95)], [(d1, 0.33), (0.80, 0.33), (0.83, 0.47), (0.94, 0.62), (0.95, 0.95)], [(1.48, 0.70), (1.62, 0.70), (1.62, 0.80), (1.48, 0.80), (1.48, 0.70)], [(-1.9, 0.33), (-1.61, 0.33)]], t=[[(-1.93, -0.66), (-0.93, -0.66), (-0.93, 0.66), (-1.93, 0.66)], [(1.98, -0.62), (1.34, -0.62), (1.34, 0.62), (1.98, 0.62)]], r=[[(-0.62, 0.92), (-0.62, 0.50), (0.62, 0.50), (0.62, 0.92)]], l=[[(-0.70, 0.45), (0.70, 0.45)]])
    if taxi:
        sq = lambda q, a, c, f: ((f == 0) & (np.abs(c - 0.545) < 0.050) & ((np.floor(a / 0.05) + np.floor((c - 0.495) / 0.05)) % 2 > 0)).astype(np.float32) * step(np.abs(a - 0.10), 0.93, 0.92); wt = lambda q, a, c, f: ((f == 0) & (np.abs(c - 0.545) < 0.050)).astype(np.float32) * step(np.abs(a - 0.10), 0.93, 0.92); body = P.carpaint('taxi', '#f2b21c', 0.0, [('#efeae0', wt, 0), ('#1b1b1d', sq, 0)], lines, 0.40, 0.05, 0.22, seed)
    else: body = P.carpaint('saloon', '#efeae0', 1.0, None, lines, 0.45, 0.18, 0.24, seed)
    sh = Shell(b, (-L, L), (-W, W), (0.24, zb), 0.10, 0.085, 0.07, tub, xs=[-1.90, -1.62, -1.4, -1.1, -0.9, -0.62, -0.3, 0.0, 0.3, 0.6, 0.86, 1.1, 1.35, 1.6, 1.90], ny=6, zs=[0.24, 0.34, 0.45, 0.55, 0.64, 0.74, 0.83])
    grille = rrect(-0.485, 0.485, 0.60, 0.80, 0.03, 2); sh.face('f', body, [ha, hr]); sh.face('t', body, only=[(-2, -0.6), (0.86, 2)]); sh.face('l', body, [grille]); sh.face('r', body); sh.rounds(body); sh.face('b', body); arches(b, sh, (fa, ra), m, body)
    # grille with chrome bars, headlamps, indicators
    sh.ring('l', grille, [(0.020, 0.0), (0.016, 0.014), (0.002, 0.014), (-0.002, -0.045)], m.chrome); sh.pane('l', grille, 0.045, m.black)
    for i in range(6): z = 0.628 + i * 0.029; bar(b, sh, 'l', [(-0.48, z), (0.0, z), (0.48, z)], 0.014, 0.004, m.chrome, -0.02)
    bar(b, sh, 'l', [(0.0, 0.60), (0.0, 0.80)], 0.035, 0.010, m.chrome, -0.03)
    for y in (-0.605, 0.605): round_lamp(b, sh.mat('l', y, 0.715), 0.078, m, m.lamp); round_lamp(b, sh.mat('l', y * 0.97, 0.545), 0.030, m, m.amber, n=10)
    # tail
    for y in (-0.60, 0.60): q = rrect(y - 0.075, y + 0.075, 0.555, 0.775, 0.018, 2); sh.ring('r', q, [(0.012, 0.0), (0.008, 0.014), (-0.002, 0.012)], m.chrome); sh.pane('r', q, -0.012, m.red); q2 = rrect(y - 0.062, y + 0.062, 0.565, 0.615, 0.01, 2); sh.pane('r', q2, -0.020, m.clear)
    plate_(b, sh.mat('r', 0, 0.655), m); plate_(b, sh.mat('l', 0, 0.36), m); round_lamp(b, sh.mat('f', 1.55, 0.752), 0.030, m, m.chrome, n=10)
    # bumpers
    for end, ya, z in (('l', -1.60, 0.455), ('r', 1.62, 0.455)):
        pr = rrect(-0.022, 0.022, -0.050, 0.050, 0.018, 1); sweep(b, sh.around(z, 0.055, ya, end, 3), pr, m.chrome); sweep(b, sh.around(z, 0.080, ya + (0.03 if end == 'l' else -0.03), end, 3), [(-0.008, -0.013), (0.008, -0.013), (0.008, 0.013), (-0.008, 0.013)], m.seal)
        for y in (-0.36, 0.36):
            with b.at(m=sh.mat(end, y, z)): rbox(b, -0.022, 0.022, -0.115, -0.03, -0.085, 0.075, m.chrome, 0.014, 'b')
    # side trim, sills, handles
    bar(b, sh, 'f', [(x, 0.675) for x in np.linspace(-1.90, 1.90, 9)], 0.020, 0.008, m.chrome); bar(b, sh, 'f', [(x, 0.265) for x in (-0.90, -0.4, 0.1, 0.5, 0.82)], 0.030, 0.006, m.dull)
    for a in (0.08, 0.84): handle(b, sh, 'f', a, 0.79, m.chrome)
    bar(b, sh, 't', [(x, 0.0) for x in (-1.90, -1.55, -1.2, -0.95)][::-1], 0.016, 0.010, m.chrome)
    floor(b, -1.8, 1.8, 0.50, 0.27, m)
    # greenhouse
    x0, x1, z0, z1 = -0.86, 1.30, 0.87, 1.400; xm = 0.17; gw = 0.735

    def house(x, y, z):
        t = (z - z0) / (z1 - z0); u = (x - xm) / (xm - x0) if x < xm else (x - xm) / (x1 - xm); k = 1 - (y / gw) ** 2; x2 = x - t * u * (0.47 if x < xm else 0.52) + (-0.045 if x < xm else 0.045) * k * abs(u) ** 4; return (x2, y * (1 - 0.165 * t - 0.03 * t * t), z + t * t * (0.030 * k + 0.018 * (1 - min(1, abs(u)) ** 2)))
    gh = Shell(b, (x0, x1), (-gw, gw), (z0, z1), 0.10, 0.10, 0.07, house, xs=[x0 + 0.10, -0.5, -0.2, 0.17, 0.5, 0.85, x1 - 0.10], ny=5, zs=[z0, 1.0, 1.15, z1 - 0.07])
    w1 = rpoly([(-0.665, 0.915), (0.115, 0.915), (0.115, 1.305), (-0.665, 1.305)], 0.030, 2); w2 = rpoly([(0.215, 0.915), (0.93, 0.915), (0.93, 1.305), (0.215, 1.305)], [0.03, 0.05, 0.05, 0.03], 2); ws = rrect(-0.605, 0.605, 0.935, 1.310, 0.055, 2); rw = rrect(-0.565, 0.565, 0.955, 1.300, 0.06, 2)
    top = P.carpaint('taxi_top' if taxi else 'saloon_top', '#f2b21c' if taxi else '#efeae0', 0.0 if taxi else 1.0, None, None, 0.35, 0.10, 0.24, seed + 1); glass = P.cabin('saloon_glass', 0.66, 0.90, 1.37, seats=[(-0.02, -0.62, -0.10, 1.10, 0.18), (-0.02, 0.10, 0.62, 1.10, 0.18), (0.78, -0.6, 0.6, 1.08, 0.2)], wheel=(-0.38, -0.34, 0.99, 0.19), far=((-0.62, 0.10), (0.24, 0.85)), seat='#7a3a2a' if not taxi else '#3c3a38', ends=(-0.62, 1.10))
    gh.face('f', top, [w1, w2]); gh.face('l', top, [ws]); gh.face('r', top, [rw]); gh.face('t', top); gh.rounds(top); gh.face('b', top)
    for q in (w1, w2): gh.window('f', q, glass, m.seal, 0.022, 0.012, 0.006, chrome=m.chrome)
    gh.window('l', ws, glass, m.seal, 0.018, 0.014, 0.007, (5, 3), chrome=m.chrome); gh.window('r', rw, glass, m.seal, 0.018, 0.014, 0.007, (5, 3), chrome=m.chrome)
    b.tube([gh.pt('f', -0.47, 0.915, -0.012), gh.pt('f', -0.47, 1.10, -0.012), gh.pt('f', -0.47, 1.305, -0.012)], 0.009, m.chrome, 5)                              # quarter light
    bar(b, gh, 'f', [(x, 1.342) for x in np.linspace(-0.74, 1.16, 6)], 0.014, 0.010, m.chrome); bar(b, gh, 'f', [(x, 0.893) for x in np.linspace(-0.76, 1.20, 5)], 0.022, 0.007, m.chrome)
    for y0, y1 in ((-0.10, -0.52), (0.42, 0.02)): p = [gh.pt('l', y0, 0.905, 0.02), gh.pt('l', (y0 + y1) / 2, 1.03, 0.022), gh.pt('l', y1, 1.12, 0.016)]; b.tube(p, 0.006, m.black, 4)
    M2 = sh.mat('f', -0.62, 0.845)                                                                                                                                     # mirror
    with b.at(m=M2): b.tube([(0, 0.0, 0.02), (0.01, -0.05, 0.075), (0.0, -0.09, 0.10)], 0.007, m.chrome, 5); turn_at_y(b, 0.0, -0.115, 0.115, m)
    if taxi:
        z = house(0.02, 0, z1)[2]; im = canvas(320, 104, '#ffd23a'); write(im, 'TAKSİ', (160, 55), 92, '#1a1a1c', spacing=5); lit = 1.0 if P.night() else 0.0; sg = P.printed('taxisign', im, 0.12, 0.3, 0.8, 1.6 * lit); sd = P.plain('taxibox', '#ffcf35', 0.3, 0.5, 0.8, emit=1.2 * lit)
        with b.at(x=0.05, z=z - 0.005): beam(b, (0, -0.52, 0.018), (0, 0.52, 0.018), 0.07, 0.022, m.black); rbox(b, -0.055, 0.055, -0.24, 0.24, 0.035, 0.185, sd, 0.02)
        for x, a in ((-0.056, True), (0.056, False)):
            q = [(x + 0.05, -0.215, z + 0.048), (x + 0.05, 0.215, z + 0.048), (x + 0.05, 0.215, z + 0.165), (x + 0.05, -0.215, z + 0.165)]; b.face(q[::-1] if a else q, sg, ([(1, 0), (0, 0), (0, 1), (1, 1)][::-1] if a else [(0, 0), (1, 0), (1, 1), (0, 1)]))
    else: rack(b, m, house, z1, seed)
    for x, st in ((xf, 8), (xr, 0)): wheel(b, x, -0.735, r, 0.165, m, 'cap', st, rimdisc('rim_saloon', '#c8c6bd', 0))
    b.extras = dict(kind='vehicle', wheels=[xf, xr], front='left'); return b


def turn_at_y(b, x, y, z, m, r=0.055):
    """Round mirror head."""
    with b.at(x=x, y=y, z=z), b.at(ry=-78): turn(b, [(0, -0.030), (r * 0.7, -0.022), (r, -0.004), (r, 0.006), (r * 0.9, 0.008)], m.chrome, 12); turn(b, [(r * 0.9, 0.008), (0, 0.009)], m.chrome, 12)


def rack(b, m, house, z1, seed):
    """Chrome roof rack with a leather suitcase and a rolled rug."""
    z = lambda x, y: house(x, y, z1)[2]; X = (-0.42, 0.86); Y = 0.50; h = 0.11
    for x in np.linspace(X[0] + 0.05, X[1] - 0.05, 5): b.tube([(x, -Y, z(x, 0) + h * .5), (x, Y, z(x, 0) + h * .5)], 0.008, m.chrome, 5)
    zz = z(0.2, 0) + h; ring = [(X[0], -Y + .06, zz), (X[0] + .06, -Y, zz), (X[1] - .06, -Y, zz), (X[1], -Y + .06, zz), (X[1], Y - .06, zz), (X[1] - .06, Y, zz), (X[0] + .06, Y, zz), (X[0], Y - .06, zz)]; b.tube(ring, 0.010, m.chrome, 6, closed=True)
    for x in (X[0] + 0.12, 0.22, X[1] - 0.12): b.tube([(x, -Y, zz), (x, -Y - 0.012, zz - h * .5), (x, -Y - 0.055, zz - h - 0.045)], 0.009, m.chrome, 5)
    lea = P.timber('leather_case', '#8a4a26', 0.1, 5, knots=0, rough=0.5); st = P.plain('strap', '#4b2a18', 0.6); br = P.plain('brassfit', '#c9a04c', 0.35, 1.6); zc = zz - h * .5 + 0.010
    rbox(b, -0.32, 0.30, -0.38, 0.10, zc, zc + 0.20, lea, 0.022); rbox(b, -0.325, 0.305, -0.386, 0.106, zc + 0.096, zc + 0.108, st, 0.004)
    for x in (-0.20, 0.18): rbox(b, x - 0.016, x + 0.016, -0.392, 0.112, zc - 0.004, zc + 0.206, st, 0.005); rbox(b, x - 0.020, x + 0.020, -0.398, -0.390, zc + 0.10, zc + 0.14, br, 0.003)
    b.tube([(-0.09, -0.392, zc + 0.115), (-0.085, -0.425, zc + 0.10), (0.065, -0.425, zc + 0.10), (0.07, -0.392, zc + 0.115)], 0.009, st, 5)
    rug = P.cloth('rug', '#a3302a', '#e9d6a8', 'thin', 9, soft=0.0, along='v', hem=False); rb = P.cloth('rugend', '#d8b98a', '#8a2a24', 'thin', 5, soft=0, hem=False)
    with b.at(x=0.60, y=0, z=zc + 0.105, rx=90): turn(b, [(0.105, -0.55), (0.105, 0.55)], rug, 14); turn(b, [(0.105, 0.55), (0.07, 0.553), (0.035, 0.550), (0, 0.553)], rb, 14)
    b.tube([(0.60 + 0.108 * math.sin(a), -0.30, zc + 0.105 + 0.108 * math.cos(a)) for a in np.linspace(-2, 2, 9)], 0.006, st, 4); b.tube([(0.60 + 0.108 * math.sin(a), 0.28, zc + 0.105 + 0.108 * math.cos(a)) for a in np.linspace(-2, 2, 9)], 0.006, st, 4)


def taxi(): return saloon('car_taxi', True, 22)


# ---------------------------------------------------------------------------------------------------- tiny city car
def citycar(name='car_city', seed=23):
    """Tiny round city car of the sixties, 3.05 m: big round lamps, chrome whiskers, folding canvas roof, cream lower half."""
    b = B(name, seed); m = M(); r = 0.250; xf, xr = -1.00, 0.98; L = 1.52; W = 0.68; zb = 0.86; z00 = 0.22

    def tub(x, y, z):
        e = smooth(abs(x), 0.95, L); s = 1 if x > 0 else -1; top = curve(x, (-L, 0.68), (-1.05, 0.775), (-0.65, 0.845), (0.4, 0.86), (1.0, 0.855), (L, 0.70)); side = curve(z, (z00, 0.90), (0.40, 0.985), (0.56, 1.0), (0.70, 0.985), (zb, 0.92)); y2 = y * side * (1 - 0.115 * abs(x / L) ** 3.2)
        z2 = z if z < 0.42 else 0.42 + (z - 0.42) * (top - 0.42) / (zb - 0.42); z2 += 0.030 * (1 - (y / W) ** 2) * smooth(z, 0.72, 0.86) + 0.045 * e * (1 - smooth(z, z00, 0.40)); return (x + s * e * 0.10 * (1 - (y / W) ** 2) - s * e * 0.05 * smooth(z, 0.55, 0.86), y2, z2)
    fa, ha = arch(xf, 0.265, 0.295, z00); ra, hr = arch(xr, 0.265, 0.295, z00, flat=0.52); d0, d1 = -0.62, 0.30
    lines = dict(f=[[(d0, 0.95), (d0, 0.45), (d0 + 0.06, 0.32), (d1, 0.32), (d1, 0.95)]], t=[[(-1.36, -0.40), (-0.86, -0.50), (-0.86, 0.50), (-1.36, 0.40), (-1.36, -0.40)]], r=[[(-0.42, 0.80), (-0.40, 0.46), (0.40, 0.46), (0.42, 0.80)]], l=[[(-0.42, 0.40), (0.42, 0.40)]])
    two = ('#e4dac6', lambda q, a, c, f: (f != 1) * step(c, 0.607, 0.601), 0.0); body = P.carpaint('citycar', '#efeae0', 1.0, two, lines, 0.45, 0.10, 0.18, seed, 0.18, 0.55)
    sh = Shell(b, (-L, L), (-W, W), (z00, zb), 0.17, 0.14, 0.11, tub, xs=[-1.35, -1.18, -0.98, -0.78, -0.55, -0.25, 0.05, 0.3, 0.55, 0.78, 0.98, 1.18, 1.35], ny=6, zs=[z00, 0.31, 0.40, 0.50, 0.60, 0.68, 0.75])
    sh.face('f', body, [ha, hr]); sh.face('t', body, only=[(-2, -0.5), (0.9, 2)]); sh.face('l', body); sh.face('r', body); sh.rounds(body); sh.face('b', body); arches(b, sh, (fa, ra), m, body, 0.014, 0.24); floor(b, -1.35, 1.35, 0.42, 0.25, m)
    bar(b, sh, 'f', [(x, 0.604) for x in (-1.32, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.32)], 0.020, 0.009, m.chrome); bar(b, sh, 'l', [(y, 0.604) for y in (-0.52, -0.26, 0, 0.26, 0.52)], 0.020, 0.009, m.chrome)
    for y in (-0.42, 0.42): round_lamp(b, sh.mat('l', y, 0.690), 0.088, m, m.lamp); round_lamp(b, sh.mat('l', y * 1.05, 0.475), 0.032, m, m.amber, n=10); round_lamp(b, sh.mat('r', y * 1.12, 0.60), 0.048, m, m.red, n=12); round_lamp(b, sh.mat('r', y * 1.12, 0.49), 0.032, m, m.amber, n=10)
    for z in (0.40, 0.435): bar(b, sh, 'l', [(-0.17, z), (0.17, z)], 0.016, 0.003, m.black, 0.0)
    for end, ya in (('l', -1.16), ('r', 1.16)): sweep(b, sh.around(0.355, 0.045, ya, end, 3), rrect(-0.018, 0.018, -0.028, 0.028, 0.012, 1), m.chrome); [b.tube([np.array(sh.pt(end, y, 0.355, 0.055)) + np.array([0, 0, -0.055]), np.array(sh.pt(end, y, 0.355, 0.075)), np.array(sh.pt(end, y, 0.355, 0.055)) + np.array([0, 0, 0.065])], 0.016, m.chrome, 6, caps=True) for y in (-0.27, 0.27)]
    plate_(b, sh.mat('r', 0, 0.60), m, 0.40, 0.09); plate_(b, sh.mat('l', 0, 0.475), m, 0.38, 0.085); handle(b, sh, 'f', 0.20, 0.76, m.chrome, 0.11); round_lamp(b, sh.mat('f', 1.18, 0.70), 0.028, m, m.chrome, n=10)
    x0, x1, z0, z1 = -0.80, 1.26, 0.83, 1.355; xm = 0.24; gw = 0.605

    def house(x, y, z):
        t = (z - z0) / (z1 - z0); u = (x - xm) / (xm - x0) if x < xm else (x - xm) / (x1 - xm); k = 1 - (y / gw) ** 2; x2 = x - t * u * (0.40 if x < xm else 0.42) + (-0.06 if x < xm else 0.06) * k * abs(u) ** 4; return (x2, y * (1 - 0.13 * t - 0.05 * t * t), z + t * t * (0.035 * k + 0.030 * (1 - min(1, abs(u)) ** 2)))
    gh = Shell(b, (x0, x1), (-gw, gw), (z0, z1), 0.13, 0.12, 0.09, house, xs=[x0 + 0.13, -0.40, -0.1, 0.24, 0.55, 0.85, x1 - 0.13], ny=6, zs=[z0, 0.95, 1.10, z1 - 0.09])
    w1 = rpoly([(-0.56, 0.885), (0.235, 0.885), (0.235, 1.245), (-0.56, 1.245)], 0.045, 3); w2 = rpoly([(0.345, 0.885), (0.98, 0.885), (0.98, 1.235), (0.345, 1.235)], [0.045, 0.09, 0.12, 0.045], 3); ws = rrect(-0.46, 0.46, 0.900, 1.250, 0.075, 3); rw = rrect(-0.40, 0.40, 0.955, 1.225, 0.08, 2)
    top = P.carpaint('citycar_top', '#efeae0', 1.0, None, dict(f=[[(0.29, 0.82), (0.29, 1.30)]]), 0.3, 0.06, 0.18, seed + 1); glass = P.cabin('citycar_glass', 0.54, 0.88, 1.33, seats=[(0.05, -0.50, -0.08, 1.06, 0.2), (0.05, 0.08, 0.50, 1.06, 0.2), (0.72, -0.5, 0.5, 1.02, 0.25)], wheel=(-0.30, -0.28, 0.95, 0.18), far=((-0.55, 0.22), (0.36, 0.95)), seat='#b5402e', ends=(-0.55, 1.05))
    gh.face('f', top, [w1, w2]); gh.face('l', top, [ws]); gh.face('r', top, [rw]); gh.face('t', top); gh.rounds(top); gh.face('b', top)
    for q in (w1, w2): gh.window('f', q, glass, m.seal, 0.018, 0.012, 0.006, chrome=m.chrome)
    gh.window('l', ws, glass, m.seal, 0.015, 0.014, 0.007, (5, 3), chrome=m.chrome); gh.window('r', rw, glass, m.seal, 0.015, 0.014, 0.007, (4, 3))
    for y0, y1 in ((-0.06, -0.38), (0.34, 0.02)): b.tube([gh.pt('l', y0, 0.875, 0.02), gh.pt('l', (y0 + y1) / 2, 1.00, 0.020), gh.pt('l', y1, 1.09, 0.014)], 0.005, m.black, 4)
    can = P.cloth('canvasroof', '#3a2d2a', soft=0, hem=True, wash=0.3); qx = (-0.22, 0.60)                                                            # canvas roof, folded back
    rows = [[gh.pt('t', x, y, 0.012 + h) for x in np.linspace(*qx, 6)] for y, h in ((-0.40, -0.010), (-0.38, 0.004), (0, 0.006), (0.38, 0.004), (0.40, -0.010))]; P.skin(b, rows, can)
    for i, x in enumerate((0.56, 0.64, 0.72)): b.tube([gh.pt('t', x, y, 0.028 + 0.008 * i) for y in (-0.41, -0.2, 0, 0.2, 0.41)], 0.030 + 0.004 * i, can, 7, caps=True)
    with b.at(m=sh.mat('f', -0.56, 0.80)): b.tube([(0, 0.0, 0.02), (0.01, -0.05, 0.08), (0.0, -0.08, 0.11)], 0.006, m.chrome, 5); turn_at_y(b, 0.0, -0.10, 0.12, m, 0.048)
    for x, st in ((xf, -10), (xr, 0)): wheel(b, x, -0.615, r, 0.14, m, 'cap', st, rimdisc('rim_city', '#efe6d2', 0))
    b.extras = dict(kind='vehicle', wheels=[xf, xr], front='left'); return b


# ---------------------------------------------------------------------------------------------------- delivery van
def van(name='van_delivery', seed=24):
    """Delivery van of a bakery, 4.3 m long and 1.97 m high; the ribbed steel roof can be ridden."""
    b = B(name, seed); m = M(); r = 0.305; xf, xr = -1.32, 1.24; L = 2.12; W = 0.83; z0, z1 = 0.30, 1.94

    def box(x, y, z):
        e = smooth(abs(x), 1.5, L); s = 1 if x > 0 else -1; u = smooth(-x, 0.75, 2.0); t = smooth(z, 1.02, 1.94); tl = max(0.0, (z - 1.02) / 0.92); y2 = y * curve(z, (z0, 0.945), (0.55, 0.99), (0.85, 1.0), (1.05, 0.985), (1.94, 0.925)) * (1 - 0.05 * e)
        return (x + s * e * 0.06 * (1 - (y / W) ** 2) + 0.42 * u * tl - 0.05 * (1 - u) * (1 if x > 1.5 else 0) * tl * e, y2, z + 0.035 * (1 - (y / W) ** 2) * smooth(z, 1.6, 1.94) + 0.05 * e * (1 - smooth(z, z0, 0.55)) - 0.02 * u * t)
    fa, ha = arch(xf, 0.33, 0.355, z0); ra, hr = arch(xr, 0.33, 0.355, z0)
    lines = dict(f=[[(-0.98, 1.80), (-0.98, 0.72), (-0.90, 0.62), (-0.72, 0.42), (-0.20, 0.42), (-0.20, 1.80), (-0.98, 1.80)], [(-0.12, 0.42), (-0.12, 1.80), (0.86, 1.80), (0.86, 0.42), (-0.12, 0.42)]], r=[[(0, 0.42), (0, 1.80)], [(-0.70, 0.42), (-0.70, 1.80), (0.70, 1.80), (0.70, 0.42), (-0.70, 0.42)]], l=[[(-0.62, 0.52), (0.62, 0.52)]])
    rib = lambda q, a, c, f: [((f == 1) * step(np.min([np.abs(q.P[:, 1] - y) for y in np.arange(-0.60, 0.61, 0.15)], 0), 0.030, 0.012) * step(np.abs(a - 0.35), 1.60, 1.57) * 0.12, '#fffdf6', 0.05), ((f == 0) * step(np.abs(c - 1.03), 0.010, 0.004) * 0.5, '#5a564e', -0.006), *P.roofwear(q, a, q.P[:, 1], (f == 1).astype(np.float32), (-1.25, -0.45, 0.35, 1.15), -1.62, 1.92, 0.60, '#8f968f')]
    vee = lambda y: 1.031 - 0.135 * (1 - np.minimum(1, np.abs(y) / 0.70)) ** 1.15
    im = canvas(1024, 380, (0, 0, 0, 0)); van_sign(im); two = ('#e6dcc9', lambda q, a, c, f: step(c - np.where(f == 2, vee(a), 1.031), -0.003, 0.003) * (f != 1) + (f == 1), 0.0); body = P.carpaint('van', '#efeae0', 1.0, two, lines, 0.50, 0.16, 0.20, seed, 0.28, 0.80, extra=rib, decals=[('f', 0.0, 1.80, 1.07, 1.74, im)])
    sh = Shell(b, (-L, L), (-W, W), (z0, z1), 0.16, 0.13, 0.10, box, xs=[-1.96, -1.66, -1.32, -0.98, -0.6, -0.2, 0.2, 0.6, 0.95, 1.24, 1.6, 1.96], ny=6, zs=[z0, 0.42, 0.55, 0.70, 0.86, 1.02, 1.28, 1.56, z1 - 0.10])
    dw = rpoly([(-0.92, 1.09), (-0.27, 1.09), (-0.27, 1.70), (-0.92, 1.70)], 0.045, 3); qw = rpoly([(-1.62, 1.09), (-1.06, 1.09), (-1.06, 1.70), (-1.62, 1.70)], [0.05, 0.045, 0.045, 0.05], 3); ws = rrect(-0.655, 0.655, 1.06, 1.70, 0.09, 2); rws = [rrect(-0.60, -0.08, 1.12, 1.66, 0.06, 2), rrect(0.08, 0.60, 1.12, 1.66, 0.06, 2)]
    sh.face('f', body, [ha, hr, dw, qw]); sh.face('l', body, [ws]); sh.face('r', body, rws); sh.face('t', P.matte(body)); sh.rounds(body); sh.face('b', body); arches(b, sh, (fa, ra), m, body, 0.014, 0.26); floor(b, -1.9, 1.9, 0.52, 0.33, m)
    glass = P.cabin('van_glass', 0.74, 1.05, 1.85, seats=[(-0.42, -0.62, -0.10, 1.42, 0.12), (-0.42, 0.10, 0.62, 1.42, 0.12)], wheel=(-0.92, -0.34, 1.16, 0.20), far=((-1.6, -1.06), (-0.90, -0.30)), seat='#4a4038', ends=(-1.7, 9), tone='#1f2226'); sh.window('f', dw, glass, m.seal, 0.020, 0.014, 0.007); sh.window('f', qw, glass, m.seal, 0.020, 0.014, 0.007); sh.window('l', ws, glass, m.seal, 0.016, 0.018, 0.008, (5, 3), chrome=m.chrome); [sh.window('r', q, glass, m.seal, 0.016, 0.014, 0.007) for q in rws]; b.tube([sh.pt('f', -0.72, 1.09, -0.010), sh.pt('f', -0.72, 1.70, -0.010)], 0.008, m.seal, 5)
    bar(b, sh, 'f', [(x, 1.03) for x in (0.92, 1.3, 1.92)], 0.030, 0.012, m.black)                                                                      # rail of the sliding door
    for y in (-0.58, 0.58): round_lamp(b, sh.mat('l', y, 0.755), 0.092, m, m.lamp); round_lamp(b, sh.mat('l', y, 0.595), 0.034, m, m.amber, n=10); q = rrect(y * 1.09 - 0.05, y * 1.09 + 0.05, 0.62, 0.90, 0.02, 2); sh.ring('r', q, [(0.010, 0), (0.006, 0.014), (-0.003, 0.012)], m.chrome); sh.pane('r', q, -0.012, m.red)
    for i in range(4): w_ = 0.36 - 0.05 * max(0, i - 2); bar(b, sh, 'l', [(-w_, 0.685 + 0.045 * i), (0, 0.685 + 0.045 * i), (w_, 0.685 + 0.045 * i)], 0.022, 0.005, m.black)
    bar(b, sh, 'l', [(y, float(vee(y))) for y in (-0.69, -0.48, -0.26, -0.10, 0.0, 0.10, 0.26, 0.48, 0.69)], 0.026, 0.014, m.chrome); bar(b, sh, 'f', [(x, 1.031) for x in (-1.95, -1.7, -1.35, -1.0)], 0.024, 0.010, m.chrome)
    with b.at(m=sh.mat('l', 0, 0.985)), b.at(rx=90): turn(b, [(0.066, 0.0), (0.064, 0.014), (0.056, 0.018)], m.chrome, 16); em = canvas(200, 200, '#a8322a'); van_badge(em); disc(b, 0.056, 0.0175, P.printed('van_badge', em, 0.1, 0.3, 0.5))
    pk = P.plain('van_peak', '#e2d8c4', 0.35, 0.5, 0.5, dirt=0.7); P.cloth2(b, lambda u, v: tuple(np.array(sh.pt('l', 0.70 - 1.40 * u, 1.735 + 0.030 * (1 - (2 * u - 1) ** 2), 0.004)) + np.array([-0.175 * (1 - v) * (1 - 0.35 * abs(2 * u - 1) ** 4), 0, -0.050 * (1 - v)])), 8, 2, pk, None, 0.012)
    for y in (-0.40, 0.40):
        with b.at(m=sh.mat('l', y, 0.44)): rbox(b, -0.022, 0.022, -0.105, -0.03, -0.085, 0.085, m.chrome, 0.014, 'b')
    cream = P.plain('van_bumper', '#dcd2be', 0.4, 0.5, 0.5, dirt=0.9)
    for end, ya in (('l', -1.72), ('r', 1.72)): sweep(b, sh.around(0.44, 0.05, ya, end, 3), rrect(-0.022, 0.022, -0.062, 0.062, 0.018, 1), cream)
    plate_(b, sh.mat('l', 0, 0.585), m); plate_(b, sh.mat('r', 0.36, 0.86), m, 0.42); handle(b, sh, 'f', -0.31, 0.98, m.chrome); handle(b, sh, 'f', -0.02, 0.98, m.chrome); handle(b, sh, 'r', 0.09, 1.0, m.chrome)
    for y0, y1 in ((-0.08, -0.55), (0.52, 0.05)): b.tube([sh.pt('l', y0, 1.045, 0.024), sh.pt('l', (y0 + y1) / 2, 1.20, 0.024), sh.pt('l', y1, 1.31, 0.018)], 0.006, m.black, 4)
    with b.at(m=sh.mat('f', -1.02, 1.12)): b.tube([(0, 0.01, 0.0), (-0.03, -0.11, 0.02), (-0.03, -0.12, 0.05)], 0.008, m.black, 5); b.tube([(0, 0.01, 0.34), (-0.03, -0.11, 0.30), (-0.03, -0.12, 0.26)], 0.008, m.black, 5); rbox(b, -0.055, -0.020, -0.19, -0.065, 0.02, 0.29, m.black, 0.014)
    for x in (xf, xr): wheel(b, x, -0.755, r, 0.18, m, 'cap', 6 if x < 0 else 0, rimdisc('rim_van', '#e9e2d3', 0))
    b.extras = dict(kind='vehicle', wheels=[xf, xr], front='left', top=sh.ridge(), surf='metal'); return b


def van_badge(im):
    """Round badge of the bakery: a loaf between two ears (invented)."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(im); d.ellipse([12, 12, 187, 187], outline='#f3e2b0', width=9); d.ellipse([46, 70, 154, 138], fill='#e2a64c'); [d.line([(100 + i * 28 - 9, 124), (100 + i * 28 + 9, 84)], fill='#8a4a1c', width=9) for i in (-1, 0, 1)]


def disc(b, r, z, mat, n=16):
    """Flat round picture in the local plane z (uv 0..1 over the disc)."""
    k = np.arange(n) * 2 * math.pi / n; b.face([(r * math.cos(a), r * math.sin(a), z) for a in k], mat, [(0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)) for a in k])


def van_sign(im):
    from PIL import ImageDraw
    d = ImageDraw.Draw(im); w, h = im.size; red, brown, gold = '#a8322a', '#5a3216', '#d99a3a'; write(im, 'TAZE EKMEK', (w * 0.64, h * 0.36), 150, red, 'BarlowCondensed-700', spacing=5, max_width=600); write(im, 'SİMİT  •  POĞAÇA  •  BÖREK', (w * 0.64, h * 0.72), 62, brown, 'BarlowCondensed-600', spacing=2, max_width=600)
    d.line([(w * 0.36, h * 0.56), (w * 0.92, h * 0.56)], fill=gold, width=5)
    cx, cy = w * 0.18, h * 0.55                                                # a loaf and ears of wheat
    for i in range(7):
        for s in (-1, 1): x, y = cx + s * (132 - i * 3), cy + 92 - i * 30; d.ellipse([x - 13, y - 21, x + 13, y + 21], fill=gold)
    d.ellipse([cx - 100, cy - 66, cx + 100, cy + 66], fill='#c67f33'); d.ellipse([cx - 90, cy - 60, cx + 80, cy + 34], fill='#d99845')
    for i in (-1, 0, 1): d.line([(cx + i * 52 - 20, cy + 26), (cx + i * 52 + 20, cy - 40)], fill='#7a4218', width=11)


# ---------------------------------------------------------------------------------------------------- shared-taxi minibus
def minibus(name='minibus', seed=25):
    """Shared-ride minibus, 5.6 m long and 2.45 m high, with a route board over the windscreen, curtains and marker lamps. The roof can be ridden."""
    b = B(name, seed); m = M(); r = 0.36; xf, xr = -1.78, 1.52; L = 2.78; W = 0.98; z0, z1 = 0.34, 2.42; bl = 1.28

    def box(x, y, z):
        e = smooth(abs(x), 2.1, L); s = 1 if x > 0 else -1; u = smooth(-x, 1.45, 2.6); tl = max(0.0, (z - bl) / (z1 - bl)); y2 = y * curve(z, (z0, 0.94), (0.62, 0.985), (0.95, 1.0), (1.25, 0.985), (z1, 0.915)) * (1 - 0.055 * e)
        return (x + s * e * 0.09 * (1 - (y / W) ** 2) + 0.36 * u * tl - (0.07 * tl * e if x > 0 else 0), y2, z + 0.050 * (1 - (y / W) ** 2) * smooth(z, 2.0, z1) + 0.06 * e * (1 - smooth(z, z0, 0.65)))
    fa, ha = arch(xf, 0.40, 0.42, z0); ra, hr = arch(xr, 0.40, 0.42, z0)
    lines = dict(f=[[(-1.34, 2.16), (-1.34, 0.62), (-1.28, 0.52), (-0.62, 0.52), (-0.62, 2.16), (-1.34, 2.16)], [(2.02, 0.62), (2.36, 0.62), (2.36, 0.88), (2.02, 0.88), (2.02, 0.62)]], r=[[(-0.44, 0.52), (-0.44, 2.10), (0.44, 2.10), (0.44, 0.52)]], l=[[(-0.72, 0.60), (0.72, 0.60)], [(-0.55, 1.14), (0.55, 1.14)]])

    def rib(q, a, c, f):
        # The roof is what the player sees most of it, from above and behind (Fener rides over three of them): it has the colour of the bus, pressed ribs, dark seams, a hatch of glass and a lid in rubber seals
        t = (f == 1).astype(np.float32); y = q.P[:, 1]; dy = np.min([np.abs(y - v) for v in (-0.66, -0.44, -0.22, 0.0, 0.22, 0.44, 0.66)], 0); lid = [(np.maximum(np.abs(a - x), np.abs(y) + 0.03), x) for x in (-0.52, 1.28)]; free = step(np.min([d for d, _ in lid], 0), 0.40, 0.42); on = t * free * step(np.abs(a - 0.1), 2.20, 2.16); L_ = []
        L_ += [((f == 0) * step(np.abs(c - 0.70), 0.012, 0.004) * step(np.abs(a - 0.1), 9, 8) * 0.5, '#4c4a45', -0.006), ((f != 1) * step(np.abs(c - 2.214), 0.013, 0.009) * 0.9, '#25262a', -0.006)]
        L_ += [(on * step(np.abs(dy - 0.030), 0.009, 0.004) * 0.55, '#1e1c1a', 0.0), (on * step(dy, 0.022, 0.014) * 0.22, '#fffdf6', 0.004), (t * free * step(np.min([np.abs(a - s) for s in (-1.62, 0.38, 2.12)], 0), 0.013, 0.008) * 0.85, '#25231f', -0.004)]
        for (d, x), col in zip(lid, ('#22323d', '#d9d4c6')): L_ += [(t * step(d, 0.375, 0.370) * 0.96, '#17181b', 0.004), (t * step(d, 0.325, 0.320) * 0.95, col, 0.006), (t * step(d, 0.325, 0.320) * step(np.abs(np.abs(y) - 0.14), 0.010, 0.006) * step(np.abs(a - x), 0.27, 0.26) * (0.5 if x > 0 else 0.0), '#5d5a52', 0.0), (t * step(np.maximum(np.abs(a - x - 0.345), np.abs(np.abs(y) - 0.20) - 0.035), 0.022, 0.018) * 0.9, '#8f949a', 0.004)]
        return L_ + P.roofwear(q, a, y, on, (-1.62, 0.38, 2.12), -2.22, 2.42, 0.60)
    def upper(q, a, c, f): return (f != 1) * step(c, 1.112, 1.118) * step(c, 2.218, 2.212)      # cream between the belt and the drip rail
    def band(q, a, c, f): return (f != 1) * step(np.abs(c - 1.015), 0.034, 0.030)
    im = canvas(900, 90, (0, 0, 0, 0)); write(im, 'YOKUŞ AŞAĞI  ·  ÇAY BAHÇESİ  ·  SAHİL', (450, 48), 74, '#7c2a22', 'BarlowCondensed-700i', spacing=3, max_width=860)
    say = canvas(620, 90, (0, 0, 0, 0)); write(say, 'YAVAŞ GİT, ÇAY SICAK', (310, 46), 74, '#7c2a22', 'BarlowCondensed-700i', spacing=2, max_width=600)
    body = P.carpaint('minibus', '#efeae0', 1.0, [('#e4dac6', upper, 0.0), ('#e4dac6', band, 0.0)], lines, 0.50, 0.20, 0.20, seed, 0.30, 0.95, extra=rib, decals=[('f', -0.50, 1.95, 1.135, 1.245, im), ('r', -0.62, 0.62, 2.045, 2.190, say)])
    sh = Shell(b, (-L, L), (-W, W), (z0, z1), 0.24, 0.17, 0.16, box, xs=[-2.54, -2.2, -1.78, -1.38, -0.98, -0.56, 0.0, 0.55, 1.1, 1.52, 1.95, 2.25, 2.54], ny=6, zs=[z0, 0.52, 0.70, 0.88, 1.10, bl, 1.55, 1.85, 2.08, z1 - 0.16])
    zz = (1.30, 2.06); X = [(-2.20, -1.46), (-1.30, -0.66), (-0.52, 0.18), (0.30, 1.00), (1.12, 1.82), (1.94, 2.40)]; wins = [rpoly([(a, zz[0]), (c, zz[0]), (c, zz[1]), (a, zz[1])], [0.08, 0.08, 0.10, 0.10], 3) for a, c in X]
    ws = rrect(-0.76, 0.76, 1.27, 2.02, 0.12, 3); rw = rrect(-0.38, 0.38, 1.36, 2.02, 0.10, 3); rw2 = [rrect(s * 0.62 - 0.14, s * 0.62 + 0.14, 1.36, 2.02, 0.08, 2) for s in (-1, 1)]; sh.face('f', body, [ha, hr, *wins]); sh.face('l', body, [ws]); sh.face('r', body, [rw, *rw2]); sh.face('t', P.matte(body)); sh.rounds(body); sh.face('b', body); arches(b, sh, (fa, ra), m, body, 0.018, 0.30); floor(b, -2.5, 2.5, 0.60, 0.40, m, 0.87, 0.18, 0.042, 0.02)
    glass = P.cabin('minibus_glass', 0.88, bl, 2.28, seats=[(-1.05, -0.66, -0.14, 1.72, 0.12)] + [(x, y0, y1, 1.70, 0.10) for x in (-0.12, 0.62, 1.36, 2.05) for y0, y1 in ((-0.72, -0.12), (0.12, 0.72))], wheel=(-1.62, -0.38, 1.36, 0.24), far=[(a, c) for a, c in X[1:]], seat='#3f5d74', ends=(-2.2, 2.55), lit=0.9)
    for i, q in enumerate(wins): sh.window('f', q, glass, m.seal, 0.018, 0.020, 0.008)
    sh.window('l', ws, glass, m.seal, 0.016, 0.022, 0.009, (6, 4), chrome=m.chrome); sh.window('r', rw, glass, m.seal, 0.016, 0.016, 0.008, (3, 3)); [sh.window('r', q, glass, m.seal, 0.016, 0.014, 0.008) for q in rw2]
    for a, c in X[2:5]: b.tube([sh.pt('f', a + 0.02, 1.74, -0.008), sh.pt('f', c - 0.02, 1.74, -0.008)], 0.009, m.chrome, 5)                                       # sliding top panes
    cur = P.cloth('curtain', '#8d3a33', '#d9b48a', 'band', soft=0)                                                                                                    # curtains tied to the pillars
    for (a, c), s in ((X[2], 1), (X[3], 1), (X[4], 1), (X[5], 1)): P.skin(b, [[sh.pt('f', a + 0.030 + u * w, z, -0.012) for u in (0, 1)] for z, w in ((1.33, 0.075), (1.50, 0.050), (1.72, 0.085), (2.02, 0.15))], cur)
    for s in (-1, 1):                                                                                                                                                 # rails for luggage along both edges of the roof
        b.tube([sh.pt('t', x, s * 0.715, h) for x, h in ((-1.86, 0.0), (-1.78, 0.062), (0.1, 0.066), (1.98, 0.062), (2.06, 0.0))], 0.014, m.chrome, 5)
        for x in (-0.85, 0.1, 1.05): b.tube([sh.pt('t', x, s * 0.715, -0.004), sh.pt('t', x, s * 0.715, 0.062)], 0.012, m.chrome, 4)
    # route board, marker lamps, headlamps, grille
    im = canvas(720, 110, '#15171c'); write(im, 'SAHİL - ÇARŞI - TEPE', (360, 58), 88, '#ffd35a', 'BarlowCondensed-600', spacing=4, max_width=680); rb = P.printed('routeboard', im, 0.1, 0.25, 0.7, 1.5 if P.night() else 0.25); q = rrect(-0.52, 0.52, 2.085, 2.225, 0.02, 1); sh.ring('l', q, [(0.024, 0.0), (0.018, 0.034), (-0.004, 0.030)], m.chrome); sh.pane('l', q, -0.027, rb, 0.5, (4, 1))
    for y in (-0.70, 0.70): round_lamp(b, sh.mat('l', y, 2.155), 0.030, m, m.amber, n=10)
    for y in (-0.66, 0.66): round_lamp(b, sh.mat('l', y, 0.90), 0.105, m, m.lamp); round_lamp(b, sh.mat('l', y * 0.99, 0.715), 0.040, m, m.amber, n=10); q = rrect(y * 1.13 - 0.055, y * 1.13 + 0.055, 0.74, 1.06, 0.02, 2); sh.ring('r', q, [(0.012, 0), (0.007, 0.016), (-0.003, 0.014)], m.chrome); sh.pane('r', q, -0.014, m.red)
    gq = rrect(-0.44, 0.44, 0.74, 1.05, 0.05, 2); sh.ring('l', gq, [(0.020, 0.0), (0.014, 0.012), (-0.002, 0.010)], m.chrome); sh.pane('l', gq, -0.002, m.black, 0.5, (4, 2))
    for i in range(5): bar(b, sh, 'l', [(-0.42, 0.785 + 0.055 * i), (0, 0.785 + 0.055 * i), (0.42, 0.785 + 0.055 * i)], 0.026, 0.012, m.chrome)
    bar(b, sh, 'f', [(x, 1.115) for x in (-2.52, -2.0, -1.4, -0.7, 0.1, 0.9, 1.7, 2.52)], 0.026, 0.012, m.chrome); bar(b, sh, 'l', [(y, 1.115) for y in (-0.78, -0.4, 0, 0.4, 0.78)], 0.026, 0.012, m.chrome)
    for end, ya in (('l', -2.22), ('r', 2.02)): sweep(b, sh.around(0.50, 0.06, ya, end, 3), rrect(-0.025, 0.025, -0.075, 0.075, 0.022, 1), m.chrome)
    plate_(b, sh.mat('l', 0, 0.62), m); plate_(b, sh.mat('r', 0, 0.80), m); handle(b, sh, 'f', -0.70, 1.20, m.chrome, 0.15); handle(b, sh, 'r', -0.36, 1.20, m.chrome)
    for y0, y1 in ((-0.12, -0.66), (0.62, 0.08)): b.tube([sh.pt('l', y0, 1.245, 0.03), sh.pt('l', (y0 + y1) / 2, 1.44, 0.030), sh.pt('l', y1, 1.58, 0.022)], 0.007, m.black, 4)
    with b.at(m=sh.mat('f', -2.24, 1.60)): b.tube([(0, 0.02, 0.36), (-0.10, -0.14, 0.40), (-0.12, -0.17, 0.30), (-0.12, -0.17, -0.12), (-0.02, 0.0, -0.20)], 0.010, m.chrome, 5); rbox(b, -0.165, -0.105, -0.29, -0.13, -0.10, 0.27, m.black, 0.018)
    for x in (xf, xr): wheel(b, x, -0.905, r, 0.20, m, 'steel', 6 if x < 0 else 0, rimdisc('rim_minibus', '#d9d2c2', 8, 0.42, 0.10))
    b.extras = dict(kind='vehicle', wheels=[xf, xr], front='left', top=sh.ridge(), surf='metal'); return b


# ---------------------------------------------------------------------------------------------------- old street tram
def tram(name='tram_old', seed=26):
    """Nostalgic single tram, 8.5 m, red and cream with gold lines and timber windows. The raised middle roof (z 3.35) can be ridden; the
    trolley pole stands at the far edge of the roof."""
    b = B(name, seed); m = M(); L = 4.05; W = 1.05; z0, z1 = 0.62, 3.02; bl = 1.52

    def box(x, y, z):
        s = 1 if x > 0 else -1; e = smooth(abs(x), 3.2, L); t = smooth(z, 2.5, z1); return (x + s * e * 0.24 * (1 - (y / W) ** 2) - s * e * 0.05 * smooth(z, 1.5, 2.9), y * curve(z, (z0, 0.90), (0.95, 0.965), (1.35, 1.0), (2.6, 1.0), (z1, 1.0)) * (1 - 0.10 * e), z + 0.07 * (1 - (y / W) ** 2) * t)
    red, cream, gold = '#9c2a22', '#e4d8ba', '#c79a3e'
    def paint(q, a, c, f): return (f != 1) * step(c, 1.462, 1.468)
    def lines_(q, a, c, f):
        g = np.zeros(q.n, np.float32); u = np.abs(a) if True else a
        for zz in (0.80, 1.40): g = np.maximum(g, (f != 1) * step(np.abs(c - zz), 0.0075, 0.0045) * ((f != 0) | (u < 2.78)))
        for xx in (2.78,): g = np.maximum(g, (f == 0) * step(np.abs(u - xx), 0.0075, 0.0045) * (c > 0.80) * (c < 1.40))
        g = np.maximum(g, (f != 1) * step(np.abs(c - 2.66), 0.006, 0.003)); return [(g, gold, 0.0008), ((f != 1) * step(np.abs(c - 1.465), 0.010, 0.004) * 0.6, '#3a2a1c', -0.004)]
    im = canvas(900, 150, (0, 0, 0, 0)); write(im, 'TEPE  –  SAHİL', (450, 80), 120, '#e0b659', 'BarlowCondensed-600', spacing=14, max_width=860); nr = canvas(200, 200, (0, 0, 0, 0)); write(nr, '7', (100, 104), 190, '#e0b659', 'BarlowCondensed-700')
    vert = [[(x, 0.70), (x, 1.44)] for x in (-1.85, -0.62, 0.62, 1.85)]; dl = lambda s: [[(s * 2.90, 2.60), (s * 2.90, 0.70), (s * 3.62, 0.70), (s * 3.62, 2.60)], [(s * 3.26, 0.70), (s * 3.26, 2.60)]]
    body = P.carpaint('tram', red, 0.0, [(cream, paint, 0.0)], dict(f=vert + dl(-1) + dl(1)), 0.35, 0.10, 0.20, seed, 0.62, 1.05, 0.0, extra=lines_, decals=[('f', -1.30, 1.30, 0.94, 1.27, im), ('l', -0.15, 0.15, 0.80, 1.10, nr)])
    sh = Shell(b, (-L, L), (-W, W), (z0, z1), 0.42, 0.30, 0.24, box, xs=[-3.63, -3.26, -2.85, -2.4, -1.85, -1.24, -0.62, 0.0, 0.62, 1.24, 1.85, 2.4, 2.85, 3.26, 3.63], ny=6, zs=[z0, 0.80, 1.0, 1.24, 1.465, 1.7, 2.1, 2.5, z1 - 0.24], m=4)
    wood = P.timber('tram_wood', '#8a5227', 0.05, 3, rough=0.40, knots=0.3); wn = [(-2.72 + 0.915 * i + 0.055, -2.72 + 0.915 * (i + 1) - 0.0) for i in range(6)]; wins = [rpoly([(a, 1.60), (c, 1.60), (c, 2.46), (a, 2.46)], [0.02, 0.02, 0.10, 0.10], 3) for a, c in wn]; dw = [P.dense(q, 0.40) for q in [rpoly([(s * 3.26 + d - 0.145, 1.02), (s * 3.26 + d + 0.145, 1.02), (s * 3.26 + d + 0.145, 2.46), (s * 3.26 + d - 0.145, 2.46)], [0.02, 0.02, 0.05, 0.05], 2) for s in (-1, 1) for d in (-0.18, 0.18)]]
    ew = [rrect(-0.33, 0.33, 1.58, 2.46, 0.06, 2), rrect(-0.70, -0.41, 1.58, 2.46, 0.05, 2), rrect(0.41, 0.70, 1.58, 2.46, 0.05, 2)]; sh.face('f', body, [*wins, *dw]); sh.face('l', body, ew); sh.face('r', body, ew); canvas_ = P.plain('tramroof', '#8f9086', 0.75, 0.2, grain=0.3, vary=0.14, scale=1.6)
    sh.face('t', canvas_); sh.rounds(body); sh.face('b', body)
    glass = P.cabin('tram_glass', 0.97, bl, 2.66, seats=[(x, y0, y1, 1.86, 0.06 * (1 if x < 0 else -1)) for x in (-2.4, -1.6, -0.75, 0.85, 1.7, 2.5) for y0, y1 in ((-0.86, -0.36), (0.36, 0.86))], far=wn, seat='#6d4424', tone='#2a211a', ends=(-3.7, 3.7), lit=1.3, eye=(-3.6, -13.5, 3.4), head=False)
    for i, q in enumerate(wins): sh.window('f', q, glass, wood, 0.035, 0.030, 0.012); a, c = wn[i]; b.tube([sh.pt('f', a + 0.01, 2.20, -0.022), sh.pt('f', c - 0.01, 2.20, -0.022)], 0.014, wood, 5)
    for q in dw: sh.window('f', q, glass, wood, 0.028, 0.020, 0.010)
    for e in 'lr': [sh.window(e, q, glass, wood, 0.028, 0.026, 0.012, (2, 2) if j == 0 else None) for j, q in enumerate(ew)]
    # raised middle roof with small panes: the riding surface
    d0, d1 = -3.55, 3.55; dk = Shell(b, (d0, d1), (-0.62, 0.62), (2.98, 3.335), 0.30, 0.14, 0.055, lambda x, y, z: (x, y, z + 0.030 * (1 - (y / 0.62) ** 2) * smooth(z, 3.2, 3.33) - 0.20 * smooth(abs(x), 2.75, 3.55) ** 1.6 * smooth(z, 3.0, 3.33)), xs=[-3.25, -2.95, -2.65, -1.75, -0.875, 0.0, 0.875, 1.75, 2.65, 2.95, 3.25], ny=4, zs=[2.98, 3.13, 3.28], m=3); vb = P.plain('tramvent', cream, 0.45, 0.4, 0.4); pn = [rrect(-2.62 + 0.875 * i + 0.10, -2.62 + 0.875 * (i + 1) - 0.09, 3.085, 3.215, 0.02, 1) for i in range(6)]; dk.face('f', vb, pn); dk.face('l', vb); dk.face('r', vb); dk.face('t', canvas_); dk.rounds(canvas_); dk.face('b', canvas_)
    vg = P.plain('ventglass', '#4d6a66', 0.12, 0.8, 1.0, emit=0.0 if not P.night() else 1.4); [(dk.ring('f', q, [(0.0, 0.001), (0.0, -0.02)], wood), dk.pane('f', q, 0.018, vg)) for q in pn]
    for y in (-0.62, 0.62): b.tube([dk.pt('t', x, y * 0.86, 0.004) for x in (-3.2, -2.65, 0, 2.65, 3.2)], 0.012, vb, 4)
    # ends: big lamp, route box, bumper, coupling, life guard
    brass = P.shine('brass', '#a8792c', 0.22, 6.0, 0.4)
    for e, sx in (('l', -1), ('r', 1)):
        round_lamp(b, sh.mat(e, 0, 1.305), 0.115, m, m.lamp if not P.night() else P.lampglass('tramlamp', '#fff0cf', 5.0), bezel=brass, n=18); [round_lamp(b, sh.mat(e, y, 0.86), 0.045, m, m.red, bezel=brass, n=10) for y in (-0.52, 0.52)]
        if P.night(): p = sh.pt(e, 0, 1.305, 0.25); b.light(*p, '#ffe9c0', 0.6, 0.06)
        q = rrect(-0.40, 0.40, 2.545, 2.70, 0.02, 1); im = canvas(560, 108, '#17181c'); write(im, 'TEPE - SAHİL', (280, 57), 88, '#f5efe0', 'BarlowCondensed-600', spacing=6, max_width=520); rb = P.printed('tramroute', im, 0.1, 0.3, 0.6, 1.4 if P.night() else 0.1); sh.ring(e, q, [(0.026, 0.0), (0.020, 0.046), (-0.004, 0.042)], wood); sh.pane(e, q, -0.038, rb, 0.5, (4, 1))
        fr = P.plain('tramframe', '#2b2a2c', 0.6, 0.4, dirt=0.9); sweep(b, sh.around(0.60, 0.05, sx * 3.3, e, 3), rrect(-0.04, 0.04, -0.07, 0.07, 0.02, 1), fr); c = np.array(sh.pt(e, 0, 0.60, 0.05)); rbox(b, min(c[0], c[0] + sx * 0.20), max(c[0], c[0] + sx * 0.20), -0.06, 0.06, 0.53, 0.63, fr, 0.015); turn_at(b, c[0] + sx * 0.17, 0, 0.62, [(0.03, 0), (0.03, 0.05), (0, 0.06)], m.dull, 8)
        for s in (-1, 1): b.tube([(sx * 3.95, s * 0.80, 0.60), (sx * 4.10, s * 0.70, 0.30), (sx * 4.05, s * 0.60, 0.16)], 0.018, fr, 5)
        for z in (0.17, 0.24, 0.31): b.tube([(sx * 4.06, -0.70, z), (sx * 4.12, 0, z), (sx * 4.06, 0.70, z)], 0.014, fr, 5)
        for a in (2.90, 3.62): b.tube([sh.pt('f', sx * a, 1.05, 0.0), sh.pt('f', sx * a, 1.10, 0.05), sh.pt('f', sx * a, 1.85, 0.05), sh.pt('f', sx * a, 1.90, 0.0)], 0.012, brass, 6)
        for i, z in enumerate((0.26, 0.46)): rbox(b, min(sx * 2.92, sx * 3.60), max(sx * 2.92, sx * 3.60), -W * 0.90 - 0.10 + i * 0.05, -0.70, z - 0.02, z + 0.02, P.timber('tramstep', '#7d6247', 0.6, 4), 0.006)
        rbox(b, min(sx * 2.90, sx * 2.93), max(sx * 2.90, sx * 2.93), -W * 0.90 - 0.08, -0.70, 0.22, 0.60, fr, 0.004); rbox(b, min(sx * 3.59, sx * 3.62), max(sx * 3.59, sx * 3.62), -W * 0.90 - 0.08, -0.70, 0.22, 0.60, fr, 0.004)
    # truck with two axles
    rbox(b, -2.75, 2.75, -0.86, -0.76, 0.50, 0.64, fr, 0.012); rbox(b, -1.95, 1.95, -0.90, -0.80, 0.30, 0.42, fr, 0.014); floor(b, -3.6, 3.6, 0.80, 0.63, m, 0.85, 0.28, 0.0, 0.0)
    for x in (-1.25, 1.25):
        with b.at(x=x, y=-0.68, z=0.375, rx=90): turn(b, [(0.40, -0.13), (0.405, -0.03), (0.375, -0.012), (0.36, 0.0), (0.32, -0.004), (0.29, -0.05), (0.12, -0.06), (0.10, 0.02), (0, 0.03)], P.shine('tramwheel', '#5a5450', 0.4, 3.0, 0.9, rust=0.5), 24)
        rbox(b, x - 0.11, x + 0.11, -0.97, -0.84, 0.27, 0.49, fr, 0.022)
        for s in (-1, 1): [rbox(b, x + s * 0.14 + min(0, s * 0.34) * (1 - i * 0.16), x + s * 0.14 + max(0, s * 0.34) * (1 - i * 0.16), -0.91, -0.85, 0.455 - i * 0.022, 0.473 - i * 0.022, fr, 0.003, 'b') for i in range(4)]
    b.tube([(-0.75, -0.86, 0.36), (0.75, -0.86, 0.36)], 0.10, P.plain('airtank', '#3a393b', 0.6, 0.4, dirt=0.9), 10, caps=True)
    # trolley pole at the far edge of the roof
    turn_at(b, 0.9, 0.99, 2.98, [(0.13, 0), (0.12, 0.06), (0.05, 0.10), (0.045, 0.24), (0, 0.26)], fr, 10); p0, p1 = np.array([0.9, 1.0, 3.20]), np.array([4.55, 1.05, 5.35]); b.tube([p0 + (p1 - p0) * t + np.array([0, 0, 0.10 * math.sin(math.pi * t)]) for t in np.linspace(0, 1, 7)], [0.034 - 0.018 * t for t in np.linspace(0, 1, 7)], fr, 6, caps=True); b.tube([p0 + np.array([-0.35, 0, -0.10]), p0 + np.array([0.5, 0, 0.18])], 0.028, m.dull, 6, caps=True); turn_at(b, 4.55, 1.05, 5.33, [(0.045, 0), (0.05, 0.03), (0.03, 0.045), (0.05, 0.06), (0.045, 0.09), (0, 0.09)], brass, 10); b.tube(P.rope((4.52, 1.05, 5.30), (4.24, 0.6, 2.2), 0.10, 8), 0.006, m.seal, 4)
    b.extras = dict(kind='vehicle', wheels=[-1.25, 1.25], front='both', top=dk.ridge(75), surf='metal'); return b
