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
        m.chrome = P.shine('chrome'); m.dull = P.shine('dullchrome', '#54575a', 0.30, 6.0, 0.6, rust=0.25); m.seal = P.plain('seal', '#1b1c1f', 0.65, 0.3); m.black = P.plain('blackpart', '#1d1e21', 0.55, 0.4); m.under = P.plain('under', '#17161a', 0.95, 0.1, dirt=0.8); m.under.dens = 0.2; m.seal.dens = 0.7; m.black.dens = 0.8; m.tyre = P.rubber('tyre', tread=46); m.white = P.plain('whitepart', '#e8e4da', 0.35, 0.5, 0.6); m.steel = P.plain('rimsteel', '#b9bbba', 0.42, 0.6, dirt=0.7); m.lamp = P.lens('headlamp', '#e9eff2'); m.red = P.lens('taillamp', '#b3161a', dark=0.62); m.amber = P.lens('amberlamp', '#e07a18', dark=0.6); m.clear = P.lens('clearlamp', '#dfe4e2', dark=0.6); m.grey = P.plain('greypart', '#7b7d7e', 0.5, 0.4)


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
        if style == 'cap': turn(b, [(r * f, -0.014), (r * (f - 0.02), -0.002, m.chrome), (r * (f - 0.05), -0.006, m.chrome), (r * (f - 0.09), -0.026), (r * 0.47, -0.034), (r * 0.40, -0.020)], rm, n); turn(b, [(r * 0.40, -0.020), (r * 0.385, -0.008), (r * 0.30, 0.004), (r * 0.17, 0.010), (r * 0.15, 0.017), (0, 0.020)], m.chrome, n)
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
    with b.at(m=M4), b.at(rx=90): turn(b, [(r * 1.22, -0.004), (r * 1.20, 0.014), (r * 1.08, 0.022), (r, 0.012)], bezel or m.chrome, n); turn(b, [(r, 0.012), (r * 0.72, 0.026), (r * 0.38, 0.035), (0, 0.038)], glass, n)


def arch(cx, cz, r, z0, n=11, flat=None):
    """Wheel opening: the line from left to right and the hole polygon (it reaches below the lower edge). flat: height at which it is cut off."""
    a = math.asin(max(-1, min(1, (z0 - cz) / r))); t = np.linspace(math.pi - a, a, n); L = np.column_stack([cx + r * np.cos(t), np.minimum(cz + r * np.sin(t), flat or 9)]); L[0, 1] = L[-1, 1] = z0; return L, np.concatenate([L, [(L[-1, 0], z0 - .1), (L[0, 0], z0 - .1)]])


def arches(b, sh, faces, m, body, lip=0.012, deep=0.26):
    for L in faces: sh.ring('f', L[::-1], [(0.030, 0.0), (0.024, lip), (0.004, lip), (0.0, 0.0)], body, False); sh.ring('f', L[::-1], [(0.0, 0.001), (0.0, -deep)], m.under, False)


def plate_(b, M4, m, w=0.46, h=0.10):
    im = canvas(368, 80, '#f3f1ea'); write(im, 'DİK İNİŞ', (184, 42), 62, '#23252b', spacing=5); t = P.printed('numberplate', im, 0.25, 0.4)
    with b.at(m=M4): P.plate(b, -w / 2, w / 2, -h / 2, h / 2, -0.022, t, 0.018, m.black)


def bar(b, sh, f, pts, w, h, mat, lo=0.0):
    """Trim that follows the body along flat points: w wide, h proud."""
    sh.ring(f, pts, [(w / 2, lo), (w * 0.22, h), (-w * 0.22, h), (-w / 2, lo)], mat, False)


def handle(b, sh, f, a, c, m, w=0.13):
    with b.at(m=sh.mat(f, a, c)): rbox(b, -w / 2, w / 2, -0.030, -0.016, -0.009, 0.011, m, 0.005, 'b'); rbox(b, -w / 2, -w / 2 + 0.022, -0.018, 0.004, -0.010, 0.012, m, 0.003, 'b'); rbox(b, w / 2 - 0.034, w / 2, -0.020, 0.004, -0.013, 0.015, m, 0.004, 'b')


def floor(b, x0, x1, y, z, m): b.quad((x0, -y, z), (x1, -y, z), (x1, y, z), (x0, y, z), m.under)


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
    grille = rrect(-0.485, 0.485, 0.60, 0.80, 0.03, 2); sh.face('f', body, [ha, hr]); sh.face('t', body, only=[(-2, -0.6), (0.86, 2)]); sh.face('l', body, [grille]); sh.face('r', body); sh.rounds(body, 'blbr'); arches(b, sh, (fa, ra), m, body)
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
    floor(b, -1.8, 1.8, 0.50, 0.27, m)
    # greenhouse
    x0, x1, z0, z1 = -0.86, 1.30, 0.87, 1.400; xm = 0.17; gw = 0.735

    def house(x, y, z):
        t = (z - z0) / (z1 - z0); u = (x - xm) / (xm - x0) if x < xm else (x - xm) / (x1 - xm); k = 1 - (y / gw) ** 2; x2 = x - t * u * (0.47 if x < xm else 0.52) + (-0.045 if x < xm else 0.045) * k * abs(u) ** 4; return (x2, y * (1 - 0.165 * t - 0.03 * t * t), z + t * t * (0.030 * k + 0.018 * (1 - min(1, abs(u)) ** 2)))
    gh = Shell(b, (x0, x1), (-gw, gw), (z0, z1), 0.10, 0.10, 0.07, house, xs=[x0 + 0.10, -0.5, -0.2, 0.17, 0.5, 0.85, x1 - 0.10], ny=5, zs=[z0, 1.0, 1.15, z1 - 0.07])
    w1 = rpoly([(-0.665, 0.915), (0.115, 0.915), (0.115, 1.305), (-0.665, 1.305)], 0.030, 2); w2 = rpoly([(0.215, 0.915), (0.93, 0.915), (0.93, 1.305), (0.215, 1.305)], [0.03, 0.05, 0.05, 0.03], 2); ws = rrect(-0.605, 0.605, 0.935, 1.310, 0.055, 2); rw = rrect(-0.565, 0.565, 0.955, 1.300, 0.06, 2)
    top = P.carpaint('taxi_top' if taxi else 'saloon_top', '#f2b21c' if taxi else '#efeae0', 0.0 if taxi else 1.0, None, None, 0.35, 0.10, 0.24, seed + 1); glass = P.cabin('saloon_glass', 0.66, 0.90, 1.37, seats=[(-0.02, -0.62, -0.10, 1.10, 0.18), (-0.02, 0.10, 0.62, 1.10, 0.18), (0.78, -0.6, 0.6, 1.08, 0.2)], wheel=(-0.38, -0.34, 0.99, 0.19), far=((-0.62, 0.10), (0.24, 0.85)), seat='#7a3a2a' if not taxi else '#3c3a38', ends=(-0.62, 1.10))
    gh.face('f', top, [w1, w2]); gh.face('l', top, [ws]); gh.face('r', top, [rw]); gh.face('t', top); gh.rounds(top, 'blbr')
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
        q = [(-0.004, -0.241, z + 0.05), (0.104, -0.241, z + 0.05), (0.104, -0.241, z + 0.165), (-0.004, -0.241, z + 0.165)]; b.quad(*q, P.plain('taxiend', '#1a1a1c', 0.4))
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
