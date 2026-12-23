"""More vehicles of the street kit: loaded pickup, small refuse lorry, scooter, moped with a crate. Same conventions as kit_street_autos.py:
they stand on z = 0 and look to the LEFT."""
import math
import numpy as np
import kit_street_parts as P
import kit_street_things as T
import surf as S
from kit_street_autos import M, arch, arches, bar, curve, floor, handle, plate_, rimdisc, round_lamp, smooth, turn_at, wheel
from kit_street_parts import C, Shell, beam, canvas, mix, rbox, rpoly, rrect, sc, spline, step, sweep, turn, write
from shape import B


# ---------------------------------------------------------------------------------------------------- pickup of a family that moves house
def pickup(name='pickup_loaded', seed=27):
    """Old pickup, 4.5 m, loaded with a wardrobe, a mattress, an armchair, a carpet and a floor lamp."""
    b = B(name, seed); m = M(); r = 0.32; xf, xr = -1.42, 1.32; L = 2.18; W = 0.80; z0, zb = 0.34, 0.98

    def tub(x, y, z):
        e = smooth(abs(x), 1.6, L); s = 1 if x > 0 else -1; tp = curve(x, (-L, 0.83), (-1.75, 0.905), (-1.0, 0.965), (-0.3, 0.98), (L, 0.98)); y2 = y * curve(z, (z0, 0.95), (0.55, 0.99), (0.74, 1.0), (zb, 0.955)) * (1 - (0.09 if x < 0 else 0.02) * e); z2 = z if z < 0.5 else 0.5 + (z - 0.5) * (tp - 0.5) / (zb - 0.5); z2 += 0.025 * (1 - (y / W) ** 2) * smooth(z, 0.80, zb) * (x < -0.2)
        return (x + s * e * 0.07 * (1 - (y / W) ** 2) * (x < 0) - s * e * 0.03 * smooth(z, 0.6, 0.98), y2, z2)
    fa, ha = arch(xf, 0.345, 0.37, z0); ra, hr = arch(xr, 0.345, 0.37, z0)
    lines = dict(f=[[(-0.92, 1.1), (-0.92, 0.52), (-0.84, 0.42), (-0.12, 0.42), (-0.12, 1.1)], [(0.04, 0.3), (0.04, 1.1)]], t=[[(-2.05, -0.62), (-1.02, -0.66), (-1.02, 0.66), (-2.05, 0.62), (-2.05, -0.62)]], r=[[(-0.70, 1.1), (-0.70, 0.52), (0.70, 0.52), (0.70, 1.1)]], l=[[(-0.6, 0.50), (0.6, 0.50)]])
    rib = lambda q, a, c, f: [((f == 0) * (a > 0.10) * step(np.abs(c - 0.66), 0.012, 0.004) * 0.45, '#5a564e', -0.006), ((f == 0) * step(np.abs(c - 0.80), 0.026, 0.022) * (a < 0.0) * 0.92, '#efe6d2', 0.0), ((f == 0) * step(np.abs(c - 0.80), 0.026, 0.022) * (a > 0.08) * 0.92, '#efe6d2', 0.0)]
    body = P.carpaint('pickup', '#efeae0', 1.0, None, lines, 0.60, 0.30, 0.22, seed, 0.30, 0.90, extra=rib); inner = P.carpaint('pickup_in', '#cfc9bc', 0.6, None, None, 0.9, 0.55, 0.5, seed + 1, 0.4, 1.2)
    sh = Shell(b, (-L, L), (-W, W), (z0, zb), 0.13, 0.12, 0.07, tub, xs=[-2.05, -1.80, -1.42, -1.05, -0.7, -0.3, 0.05, 0.5, 0.95, 1.32, 1.7, 2.05], ny=6, zs=[z0, 0.44, 0.56, 0.68, 0.80, 0.91])
    sh.face('f', body, [ha, hr]); sh.face('l', body); sh.face('r', body); sh.face('t', body, only=[(-3, -0.25)]); sh.rounds(body); sh.face('b', body); arches(b, sh, (fa, ra), m, body, 0.016, 0.28); floor(b, -2.0, 2.0, 0.5, 0.36, m)
    # cargo bed
    x0, x1, yb, zf = 0.06, 2.05, 0.67, 0.60; b.quad((x0, -yb, zf), (x1, -yb, zf), (x1, yb, zf), (x0, yb, zf), inner); b.quad((x1, yb, zf), (x0, yb, zf), (x0, yb, 0.975), (x1, yb, 0.975), inner, 0.5) if False else b.quad((x0, yb, zf), (x1, yb, zf), (x1, yb, 0.975), (x0, yb, 0.975), inner); b.quad((x1, yb, zf), (x1, -yb, zf), (x1, -yb, 0.97), (x1, yb, 0.97), inner); b.quad((x1, -yb, zf), (x0, -yb, zf), (x0, -yb, 0.97), (x1, -yb, 0.97), inner)
    [b.tube([(x0 + 0.06, y, 0.99), (x0 + 0.10, y, 1.05), (x1 - 0.10, y, 1.05), (x1 - 0.02, y, 0.99)], 0.014, m.dull, 6) for y in (-0.70, 0.70)]
    # cab
    hx0, hx1, hz0, hz1 = -1.02, 0.03, 0.95, 1.60; xm = -0.45; gw = 0.735

    def house(x, y, z): t = (z - hz0) / (hz1 - hz0); u = (x - xm) / (xm - hx0) if x < xm else (x - xm) / (hx1 - xm); k = 1 - (y / gw) ** 2; return (x + t * (0.36 if x < xm else -0.05) * abs(u) * (1 if x < xm else 1) - (0.05 * k * abs(u) ** 4 if x < xm else 0), y * (1 - 0.11 * t - 0.03 * t * t), z + t * t * 0.035 * k)
    gh = Shell(b, (hx0, hx1), (-gw, gw), (hz0, hz1), 0.11, 0.11, 0.08, house, xs=[hx0 + .11, -0.70, -0.45, -0.2, hx1 - .11], ny=6, zs=[hz0, 1.10, 1.30, hz1 - 0.08]); top = P.carpaint('pickup_top', '#efeae0', 1.0, None, dict(f=[[(-0.12, 0.9), (-0.12, 1.55)]]), 0.45, 0.16, 0.22, seed + 1); w1 = rpoly([(-0.80, 1.02), (-0.18, 1.02), (-0.18, 1.48), (-0.80, 1.48)], [0.03, 0.04, 0.05, 0.05], 3); ws = rrect(-0.58, 0.58, 1.02, 1.48, 0.08, 3)
    glass = P.cabin('pickup_glass', 0.64, 1.0, 1.55, seats=[(-0.18, -0.58, -0.04, 1.26, 0.12), (-0.18, 0.04, 0.58, 1.26, 0.12)], wheel=(-0.62, -0.32, 1.10, 0.20), far=((-0.80, -0.18),), seat='#6b4a35', ends=(-0.95, 0.0))
    gh.face('f', top, [w1]); gh.face('l', top, [ws]); gh.face('r', top); gh.face('t', top); gh.rounds(top); gh.face('b', top); gh.window('f', w1, glass, m.seal, 0.018, 0.013, 0.007); gh.window('l', ws, glass, m.seal, 0.015, 0.015, 0.008, (5, 3), chrome=m.chrome); b.tube([gh.pt('f', -0.62, 1.02, -0.01), gh.pt('f', -0.62, 1.48, -0.01)], 0.007, m.seal, 5)
    # face: grille with round lamps, bumpers, mirrors, wipers
    gq = rrect(-0.66, 0.66, 0.59, 0.80, 0.07, 3); sh.ring('l', gq, [(0.020, 0.0), (0.014, 0.014), (-0.002, 0.010)], m.chrome); sh.pane('l', gq, -0.002, m.black, 0.5, (5, 2)); [bar(b, sh, 'l', [(y, z) for y in (-0.40, -0.2, 0, 0.2, 0.40)], 0.018, 0.010, m.chrome) for z in (0.625, 0.66, 0.695, 0.73, 0.765)]
    for y in (-0.53, 0.53): round_lamp(b, sh.mat('l', y, 0.695, 0.008), 0.088, m, m.lamp); round_lamp(b, sh.mat('l', y, 0.525), 0.032, m, m.amber, n=10); q = rrect(y * 1.38 - 0.045, y * 1.38 + 0.045, 0.60, 0.80, 0.02, 2); sh.ring('r', q, [(0.010, 0), (0.006, 0.014), (-0.003, 0.012)], m.chrome); sh.pane('r', q, -0.012, m.red)
    for end, ya in (('l', -1.86), ('r', 1.80)): sweep(b, sh.around(0.43, 0.05, ya, end, 3), rrect(-0.022, 0.022, -0.055, 0.055, 0.018, 1), m.chrome if end == 'l' else m.dull)
    plate_(b, sh.mat('l', 0, 0.43, 0.075), m, 0.42, 0.09); plate_(b, sh.mat('r', 0, 0.70), m, 0.42); handle(b, sh, 'f', -0.24, 0.90, m.chrome)
    for y0, y1 in ((-0.06, -0.48), (0.46, 0.05)): b.tube([gh.pt('l', y0, 1.0, 0.022), gh.pt('l', (y0 + y1) / 2, 1.15, 0.022), gh.pt('l', y1, 1.27, 0.016)], 0.006, m.black, 4)
    with b.at(m=gh.mat('f', -0.84, 1.06)): b.tube([(0, 0.01, 0), (-0.02, -0.10, 0.04), (-0.02, -0.13, 0.08)], 0.007, m.chrome, 5); rbox(b, -0.05, -0.02, -0.21, -0.07, 0.03, 0.20, m.chrome, 0.012)
    for x in (xf, xr): wheel(b, x, -0.735, r, 0.17, m, 'cap', 7 if x < 0 else 0, rimdisc('rim_pickup', '#e4dccb', 0))
    # ---- the load
    s = T.Set(); wal = P.timber('wardrobe', '#7a4a28', 0.10, 5, rough=0.42, knots=0.6); wal2 = P.timber('wardrobe2', '#93603a', 0.08, 6, rough=0.42, knots=0.4)
    with b.at(x=0.42, y=0.0, z=zf + 0.02):                                       # wardrobe across the bed, its back towards the cab
        rbox(b, -0.27, 0.27, -0.60, 0.60, 0.06, 1.34, wal, 0.012, along='z'); rbox(b, -0.31, 0.31, -0.64, 0.64, 1.34, 1.41, wal2, 0.016, along='y'); rbox(b, -0.30, 0.30, -0.63, 0.63, 0.0, 0.07, wal2, 0.012, along='y')
        P.plate(b, -0.20, 0.20, 0.16, 1.24, -0.606, wal2, 0.006); [b.box(-0.23, 0.23, -0.618, -0.600, z, z + 0.018, wal, 'b') for z in (0.12, 1.25)]
    ti = P.cloth('ticking', '#e9e4d4', '#7f9db0', 'thin', 16, soft=0.0); 
    with b.at(x=0.80, y=0.0, z=zf + 0.02, ry=9): rbox(b, -0.075, 0.075, -0.64, 0.64, 0.0, 1.22, ti, 0.05, 'u'); [b.tube([(sx, -0.60, 0.05), (sx, -0.645, 0.6), (sx, -0.60, 1.20)], 0.008, P.plain('piping', '#6d8ea3', 0.8, 0.1), 4) for sx in (-0.07, 0.07)]
    vel = P.plain('velour', '#a8322c', 0.85, 0.15, vary=0.22, scale=4, grain=0.2, dirt=0.4); leg = s.walnut
    with b.at(x=1.52, y=-0.12, z=zf + 0.10, rot=52): rbox(b, -0.38, 0.38, -0.30, 0.34, 0.06, 0.30, vel, 0.05); rbox(b, -0.27, 0.27, -0.34, 0.24, 0.29, 0.44, vel, 0.05); rbox(b, -0.37, 0.37, 0.20, 0.38, 0.20, 0.88, vel, 0.07); [rbox(b, min(q, q + 0.13 * k), max(q, q + 0.13 * k), -0.33, 0.30, 0.10, 0.56, vel, 0.05) for q, k in ((-0.40, 1), (0.40, -1))]; [b.tube([(x, y, 0.07), (x * 1.06, y * 1.06, -0.08)], [0.024, 0.016], leg, 7, caps=True) for x in (-0.30, 0.30) for y in (-0.25, 0.28)]
    with b.at(x=1.56, y=0.36, z=zf + 1.30, rot=20, rx=180): T.chair(b, s)
    ru = P.kilim('kilim_roll', 3, n=9, m=5); L_ = 1.75; rows = [[(0.16 + 1.72 * u + 0.0, 0.10 + 0.105 * math.cos(a), 2.13 + 0.105 * math.sin(a) - 0.10 * (u - 0.2) ** 2) for u in np.linspace(0, 1, 7)] for a in np.linspace(0, -2 * math.pi, 13)]; P.skin(b, rows, ru, uv=(1, 1)); end = P.cloth('kilim_end', '#c9b48c', '#8a2b24', 'stripe', 9, soft=0); b.face([rows[i][0] for i in range(12)][::-1], end, [(0.5 + 0.5 * math.cos(a), 0.5 + 0.5 * math.sin(a)) for a in np.linspace(0, -2 * math.pi, 13)[:12]][::-1], flip=True); b.face([rows[i][-1] for i in range(12)], end, flip=True)
    turn_at(b, 1.95, 0.42, zf, [(0.13, 0), (0.13, 0.02), (0.02, 0.05), (0.013, 0.06), (0.013, 1.22), (0.02, 1.23)], s.brass, 10); sh_ = P.cloth('lampshade', '#e8d6ac', '#c9853a', 'band', soft=0.4); turn_at(b, 1.95, 0.42, zf + 1.16, [(0.20, 0.0), (0.11, 0.27)], sh_, 14); turn_at(b, 1.95, 0.42, zf + 1.16, [(0.108, 0.268), (0.196, 0.002)], sh_, 14)
    b.tube([(0.30, -0.70, 1.05), (0.36, -0.66, 1.60), (0.44, -0.62, 2.03), (0.50, 0.0, 2.24), (0.52, 0.62, 2.03), (0.5, 0.70, 1.05)], 0.009, s.rope, 5); b.tube([(1.0, -0.70, 1.05), (0.98, -0.62, 1.72), (1.02, 0.0, 1.98), (1.02, 0.10, 2.23), (1.05, 0.22, 2.0), (1.1, 0.70, 1.05)], 0.009, s.rope, 5)
    b.extras = dict(kind='vehicle', wheels=[xf, xr], front='left'); return b


# ---------------------------------------------------------------------------------------------------- small refuse lorry
def lorry(name='refuse_lorry', seed=28):
    """Small refuse lorry, 5.5 m long and 2.55 m high, cab over the engine, press at the rear. The roof of the container can be ridden."""
    b = B(name, seed); m = M(); r = 0.37; xf, xr = -1.92, 1.02; W = 0.96; z0, z1 = 0.46, 2.16
    cx = -1.98; hl = 0.74

    def cab(x, y, z): e = smooth(cx - x, 0.35, hl); t = max(0, (z - 1.22) / (z1 - 1.22)); return (x - e * 0.07 * (1 - (y / W) ** 2) + 0.16 * smooth(cx - x, 0.0, hl) * t, y * curve(z, (z0, 0.96), (0.8, 1.0), (1.2, 0.995), (z1, 0.91)), z + 0.03 * (1 - (y / W) ** 2) * smooth(z, 1.9, z1))
    fa, ha = arch(xf, 0.40, 0.43, z0); green = '#2f7d5b'
    lines = dict(f=[[(-2.42, 2.02), (-2.42, 1.0), (-2.36, 0.92), (-1.50, 0.92), (-1.50, 2.02), (-2.42, 2.02)]], l=[[(-0.72, 1.12), (0.72, 1.12)]])
    band = lambda q, a, c, f: step(np.abs(c - 1.06), 0.055, 0.050) * (f != 1); body = P.carpaint('lorry', '#efeae0', 1.0, (green, band, 0.0), lines, 0.60, 0.22, 0.24, seed, 0.35, 1.0)
    sh = Shell(b, (cx - hl, cx + hl), (-W, W), (z0, z1), 0.15, 0.15, 0.12, cab, xs=[-2.57, -2.35, -2.10, -1.85, -1.6, -1.39], ny=6, zs=[z0, 0.62, 0.80, 0.98, 1.16, 1.45, 1.78, z1 - .12])
    dw = rpoly([(-2.34, 1.27), (-1.58, 1.27), (-1.58, 1.92), (-2.34, 1.92)], [0.05, 0.05, 0.07, 0.07], 3); ws = rrect(-0.80, 0.80, 1.22, 1.93, 0.09, 3); sh.face('f', body, [ha, dw]); sh.face('l', body, [ws]); sh.face('r', body); sh.face('t', body); sh.rounds(body); sh.face('b', body); arches(b, sh, (fa,), m, body, 0.02, 0.30)
    glass = P.cabin('lorry_glass', 0.86, 1.2, 2.05, seats=[(-1.52, -0.72, -0.16, 1.62, 0.10), (-1.52, 0.16, 0.72, 1.62, 0.10)], wheel=(-2.28, -0.42, 1.30, 0.23), far=((-2.34, -1.58),), seat='#3e5b52', ends=(-2.6, -1.3)); sh.window('f', dw, glass, m.seal, 0.018, 0.016, 0.008); sh.window('l', ws, glass, m.seal, 0.016, 0.020, 0.009, (6, 3))
    b.tube([sh.pt('f', -2.10, 1.27, -0.01), sh.pt('f', -2.10, 1.92, -0.01)], 0.008, m.seal, 5); gq = rrect(-0.40, 0.40, 0.66, 0.94, 0.05, 2); sh.ring('l', gq, [(0.020, 0.0), (0.014, 0.012), (-0.002, 0.010)], m.black); sh.pane('l', gq, -0.002, m.black, 0.5, (4, 2)); [bar(b, sh, 'l', [(-0.38, z), (0, z), (0.38, z)], 0.022, 0.014, m.grey) for z in (0.70, 0.76, 0.82, 0.88)]
    im = canvas(620, 120, (0, 0, 0, 0)); write(im, 'TEMİZ SOKAK', (310, 64), 104, '#f6efdc', 'BarlowCondensed-700i', spacing=4, max_width=600)
    for y in (-0.66, 0.66): round_lamp(b, sh.mat('l', y, 0.80), 0.10, m, m.lamp); round_lamp(b, sh.mat('l', y * 1.0, 0.615), 0.036, m, m.amber, n=10); round_lamp(b, sh.mat('l', y * 0.96, 2.02), 0.028, m, m.amber, n=10)
    sweep(b, sh.around(0.50, 0.06, -2.36, 'l', 3), rrect(-0.03, 0.03, -0.10, 0.10, 0.02, 1), P.plain('lorry_bumper', '#3a3d40', 0.5, 0.4, dirt=0.8)); plate_(b, sh.mat('l', 0, 0.50, 0.10), m); handle(b, sh, 'f', -1.62, 1.16, m.black); ws_ = P.printed('lorry_warn2', _stripes(420, 130), 0.3, 0.45)
    for y in (-0.60, 0.60):
        with b.at(m=sh.mat('l', y, 0.50, 0.096)): P.plate(b, -0.20, 0.20, -0.062, 0.062, -0.004, ws_, 0.004)
    P.cloth2(b, lambda u, v: tuple(np.array(sh.pt('l', 0.80 - 1.60 * u, 1.965 + 0.022 * (1 - (2 * u - 1) ** 2), 0.004)) + np.array([-0.21 * (1 - v) * (1 - 0.30 * abs(2 * u - 1) ** 4), 0, -0.055 * (1 - v)])), 8, 2, P.plain('lorry_peak', '#2b2e31', 0.4, 0.5, 0.4, dirt=0.7), None, 0.014)
    for y0, y1 in ((-0.10, -0.62), (0.60, 0.08)): b.tube([sh.pt('l', y0, 1.20, 0.03), sh.pt('l', (y0 + y1) / 2, 1.38, 0.030), sh.pt('l', y1, 1.52, 0.022)], 0.007, m.black, 4)
    with b.at(m=sh.mat('f', -2.44, 1.45)): b.tube([(0, 0.02, 0.40), (-0.12, -0.16, 0.42), (-0.14, -0.20, 0.30), (-0.14, -0.20, -0.10), (-0.02, 0.0, -0.16)], 0.011, m.black, 5); rbox(b, -0.175, -0.115, -0.33, -0.14, -0.08, 0.30, m.black, 0.018)
    b.tube([(-2.0, -0.30, z1 + 0.05), (-2.0, 0.30, z1 + 0.05)], 0.035, m.black, 6); beac = P.plain('beacon', '#e58a18', 0.15, 0.6, 1.0, emit=0.4 if P.night() else 0.0); [turn_at(b, -2.0, y, z1 + 0.05, [(0.075, 0), (0.078, 0.03), (0.070, 0.12), (0.045, 0.15), (0, 0.155)], beac, 12) for y in (-0.45, 0.45)]
    # chassis, tanks, wheels
    fr = P.plain('lorryframe', '#2b2a2c', 0.65, 0.35, dirt=0.9); rbox(b, -1.3, 2.35, -0.44, -0.34, 0.50, 0.68, fr, 0.01); floor(b, -2.6, 2.4, 0.85, 0.60, m, 0.86, 0.0); rbox(b, -1.12, -0.42, -0.90, -0.52, 0.40, 0.72, P.plain('lorrytank', '#8d9194', 0.4, 0.5, dirt=0.8), 0.06); [b.box(x - 0.02, x + 0.02, -0.907, -0.50, 0.395, 0.725, fr, 'b') for x in (-0.95, -0.58)]
    for x in (xf, xr): wheel(b, x, -0.90, r, 0.22, m, 'steel', 6 if x < 0 else 0, rimdisc('rim_lorry', '#c9c3b4', 8, 0.42, 0.10))
    P.skin(b, [[(xr + 0.46 * math.cos(a), y, 0.37 + 0.46 * math.sin(a)) for y in (-0.95, -0.62)][::-1] for a in np.linspace(math.radians(8), math.radians(172), 9)], fr, flip=False); P.skin(b, [[(xr + 0.47 * math.cos(a), y, 0.37 + 0.47 * math.sin(a)) for y in (-0.95, -0.62)] for a in np.linspace(math.radians(8), math.radians(172), 9)], fr)
    # container: ribbed sides, green lower band, slogan
    X0, X1, Z0, Z1 = -1.14, 1.72, 0.86, 2.52
    def boxw(x, y, z): return (x, y, z)
    slog = canvas(1000, 300, (0, 0, 0, 0)); write(slog, 'TEMİZ SOKAK', (500, 110), 170, green, 'BarlowCondensed-700i', spacing=6, max_width=960); write(slog, 'GÜZEL MAHALLE', (500, 235), 92, '#5a5a52', 'BarlowCondensed-600', spacing=8, max_width=900)
    seam = dict(f=[[(x, 0.8), (x, 2.6)] for x in (-0.18, 0.76)]); cont = P.carpaint('lorry_box', '#efeae0', 1.0, (green, lambda q, a, c, f: (f != 1) * step(c, 1.165, 1.155), 0.0), seam, 0.55, 0.24, 0.30, seed + 1, 0.95, 1.6, extra=lambda q, a, c, f: P.roofwear(q, a, q.P[:, 1], (f == 1).astype(np.float32), (-0.65, -0.18, 0.29, 0.76, 1.24), X0, X1, 0.86), decals=[('f', -0.72, 1.30, 1.42, 2.02, slog)])
    bx = Shell(b, (X0, X1), (-0.98, 0.98), (Z0, Z1), 0.05, 0.05, 0.10, lambda x, y, z: (x, y, z + 0.025 * (1 - (y / 0.98) ** 2) * smooth(z, 2.3, Z1)), xs=[X0 + .05, -0.65, -0.18, 0.29, 0.76, 1.24, X1 - .05], ny=6, zs=[Z0, 1.16, 1.6, 2.0, Z1 - .10]); bx.face('f', cont); bx.face('l', cont); bx.face('r', cont); bx.face('t', P.matte(cont)); bx.rounds(cont); bx.face('b', cont)
    for x in (-1.10, 1.66): rbox(b, x - 0.035, x + 0.035, -1.015, -0.975, Z0 - 0.02, Z1 - 0.09, cont, 0.01, 'b', 'z')
    rbox(b, X0 - 0.0, X1, -1.025, -0.975, Z0 - 0.05, Z0 + 0.03, fr, 0.01, 'b'); rbox(b, X0, X1, -1.018, -0.975, Z1 - 0.17, Z1 - 0.10, cont, 0.012, 'b')
    for z in np.arange(5) * 0.28 + 1.0: b.tube([(X0 - 0.06, -0.80, z), (X0 - 0.06, -0.45, z)], 0.012, m.dull, 5)
    [b.tube([(X0 - 0.06, y, 0.9), (X0 - 0.06, y, 2.3)], 0.014, m.dull, 5) for y in (-0.80, -0.45)]
    # rear press
    pr = P.carpaint('lorry_rear', green, 0.0, None, None, 0.60, 0.35, 0.35, seed + 2, 0.7, 1.5); poly = [(X1, 0.62), (2.42, 0.62), (2.62, 0.86), (2.62, 1.20), (2.20, 2.30), (2.06, 2.44), (X1, 2.44)]; b.prism(poly, -0.94, 0.94, pr); st = P.printed('lorry_warn', _stripes(), 0.35, 0.5); 
    b.quad((2.625, -0.90, 0.88), (2.625, 0.90, 0.88), (2.625, 0.90, 1.16), (2.625, -0.90, 1.16), st); P.plate(b, 1.80, 2.52, 0.66, 0.80, -0.956, st, 0.012)
    for p, q, w in (((1.86, 2.28), (2.44, 1.10), 0.045), ((1.86, 2.28), (2.18, 1.63), 0.062)): b.tube([(p[0], -0.99, p[1]), (q[0], -0.99, q[1])], w * 0.6, m.chrome if w < 0.05 else fr, 8, caps=True)
    for x, z in ((1.86, 2.28), (2.44, 1.10)):
        with b.at(x=x, y=-1.03, z=z, rx=90): turn(b, [(0.06, -0.08), (0.06, 0.0), (0.03, 0.012), (0, 0.012)], fr, 10)
    rbox(b, 2.30, 2.74, -0.90, 0.90, 0.40, 0.45, fr, 0.01); [b.tube([(2.66, y, 1.0), (2.72, y, 1.08), (2.60, y, 1.6), (2.52, y, 1.6)], 0.015, P.plain('grab', '#e0a21c', 0.4, 0.4), 6) for y in (-0.86, 0.86)]
    round_l = lambda y: turn_at(b, 0, 0, 0, [(0, 0), (0, 0.001)], m.red, 3)
    for y in (-0.80, 0.80): b.box(2.62, 2.65, y - 0.09, y + 0.09, 0.66, 0.76, m.red, 'l')
    bm = P.plain('broomhead', '#c9a24a', 0.9, 0.1, grain=0.6); b.tube([(-0.9, -1.045, 1.30), (0.75, -1.045, 1.24)], 0.014, T.Set().oak, 6, caps=True); P.loft(b, [P.ring(x, -1.045, 1.30 - 0.0364 * (x + 0.9), w, h, 2.4, 8) for x, w, h in ((0.74, 0.02, 0.05), (0.82, 0.03, 0.12), (1.15, 0.035, 0.17))], bm); [b.box(x - 0.02, x + 0.02, -1.07, -0.98, 1.24, 1.33, fr, 'b') for x in (-0.6, 0.45)]
    b.extras = dict(kind='vehicle', wheels=[xf, xr], front='left', top=bx.ridge(50), surf='metal'); return b


def _stripes(w=900, h=140):
    from PIL import ImageDraw
    im = canvas(w, h, '#f4eedd'); d = ImageDraw.Draw(im)
    for x in range(-200, w + 200, 140): d.polygon([(x, h), (x + 70, h), (x + 70 + h, 0), (x + h, 0)], fill='#b5281e')
    return im


# ---------------------------------------------------------------------------------------------------- two-wheelers
def scooter(name='scooter', seed=29):
    """Classic steel scooter, 1.75 m, on its stand: leg shield, round cowls, two-tone seat."""
    b = B(name, seed); m = M(); body = P.carpaint('scooter', '#efeae0', 1.0, None, None, 0.35, 0.10, 0.16, seed, 0.12, 0.5); s = T.Set(); r = 0.215; xf, xr = -0.62, 0.56; tn = P.plain('scooter_seat', '#6b3d22', 0.5, 0.5, 0.3, vary=0.15); rub = P.plain('scooter_mat', '#2b2b2e', 0.8, 0.2, dirt=0.6)
    with b.at(rx=2):
        for x, st in ((xf, 14), (xr, 0)):
            with b.at(x=x, y=0, z=r, rot=st if x < 0 else 0), b.at(rx=90): turn(b, [(0.115, -0.045), (0.19, -0.048), (r, -0.030), (r, 0.030), (0.19, 0.048), (0.115, 0.045)], m.tyre, 20); turn(b, [(0.115, 0.044), (0.108, 0.050), (0.09, 0.036), (0.05, 0.030), (0.045, 0.048), (0, 0.055)], m.steel, 16)
        # rear body with cowls
        ring = lambda x, z, w, h, p=2.5: P.ring(x, 0, z, w, h, p, 12); P.loft(b, [ring(0.05, 0.40, 0.10, 0.14), ring(0.14, 0.47, 0.15, 0.21), ring(0.30, 0.51, 0.165, 0.235), ring(0.55, 0.52, 0.165, 0.215), ring(0.78, 0.49, 0.14, 0.165), ring(0.90, 0.45, 0.10, 0.11), ring(0.955, 0.43, 0.04, 0.05)], body)
        for sy in (-1, 1):
            rows = [P.ring(x, sy * 0.155, z, w, h, 2.2, 10) for x, z, w, h in ((0.18, 0.43, 0.02, 0.03), (0.24, 0.43, 0.075, 0.10), (0.40, 0.44, 0.105, 0.145), (0.60, 0.44, 0.105, 0.145), (0.78, 0.42, 0.075, 0.11), (0.86, 0.41, 0.02, 0.03))]; P.loft(b, rows, body); b.tube([(x, sy * (0.155 + 0.104 * math.sin(math.pi * min(1, max(0, (x - 0.17) / 0.70))) ** 0.55), 0.445) for x in np.linspace(0.22, 0.82, 7)], 0.006, m.chrome, 5)
            [b.box(x, x + 0.012, sy * 0.262 - 0.004, sy * 0.262 + 0.004, 0.36, 0.41, m.black, 'b') for x in (0.44, 0.47, 0.50, 0.53, 0.56)]
        # floor board and leg shield
        pf = lambda u, v: (-0.36 + 0.46 * u, -0.235 + 0.47 * v, 0.265 + 0.012 * math.sin(math.pi * v)); P.cloth2(b, pf, 3, 4, body, None, 0.03); [b.quad((x0, y, 0.240), (x1, y, 0.240), (x1, y, 0.266), (x0, y, 0.266), body, 0.5) for x0, x1, y in ((-0.36, 0.10, -0.235), (0.10, -0.36, 0.235))]; b.quad((0.10, -0.235, 0.240), (0.10, 0.235, 0.240), (0.10, 0.235, 0.268), (0.10, -0.235, 0.268), body, 0.5); [rbox(b, -0.30, 0.06, y - 0.012, y + 0.012, 0.283, 0.295, rub, 0.004, 'u') for y in (-0.16, -0.08, 0.08, 0.16)]
        def shield(u, v): y = (0.235 + 0.045 * math.sin(math.pi * min(1, v * 1.1)) - 0.085 * v ** 7) * (2 * u - 1); return (-0.36 - 0.115 * v + 0.05 * (2 * u - 1) ** 2 * (0.4 + v) - 0.05 * (1 - v) ** 4 * 0, -y, 0.265 + 0.62 * v - 0.085 * v ** 3 * (2 * u - 1) ** 4)
        P.cloth2(b, shield, 10, 12, body, None, 0.022); edge = [shield(0, v) for v in np.linspace(0, 1, 13)] + [shield(u, 1) for u in np.linspace(0, 1, 11)[1:]] + [shield(1, v) for v in np.linspace(1, 0, 13)[1:]]; b.tube(edge, 0.010, m.chrome, 5)
        P.loft(b, [ring(x, z, w, h, 2.2) for x, z, w, h in ((-0.50, 0.60, 0.012, 0.18), (-0.475, 0.62, 0.05, 0.22), (-0.43, 0.62, 0.065, 0.24))], body)
        # front wheel: mudguard, fork
        with b.at(x=xf, z=r, rot=14):
            tp = lambda a: min(1.0, 0.30 + 0.70 * math.sqrt(max(0.0, min(1.0, (math.radians(200) - a) / 0.75)))) * min(1.0, 0.45 + 0.55 * math.sqrt(max(0.0, min(1.0, (a - math.radians(14)) / 0.6)))); P.skin(b, [[((0.262 - 0.050 * t * t) * math.cos(a), 0.092 * t * tp(a), (0.262 - 0.055 * t * t) * math.sin(a) + 0.01) for t in (-1, -0.72, -0.38, 0, 0.38, 0.72, 1)][::-1] for a in np.linspace(math.radians(14), math.radians(200), 17)], body, flip=True); b.tube([(0.0, -0.075, 0.0), (0.07, -0.075, 0.12), (0.12, -0.04, 0.30)], 0.020, m.steel, 7, caps=True); b.tube([(0.02, -0.095, 0.02), (0.08, -0.09, 0.22)], 0.017, m.chrome, 7, caps=True)
        b.tube([(-0.53, 0, 0.40), (-0.455, 0, 0.94)], 0.028, body, 8)
        # headset, lamp, bars, mirror
        with b.at(x=-0.455, y=0, z=0.985, rot=14):
            P.loft(b, [ring(x, z, w, h, 2.2) for x, z, w, h in ((-0.105, 0.0, 0.062, 0.062), (-0.06, 0.0, 0.075, 0.075), (0.0, 0.0, 0.068, 0.062), (0.06, -0.01, 0.035, 0.03))], body)
            with b.at(x=-0.105, ry=-90): turn(b, [(0.066, -0.004), (0.068, 0.010), (0.058, 0.016)], m.chrome, 16); turn(b, [(0.058, 0.014), (0.03, 0.026), (0, 0.030)], m.head(0.058), 16)
            b.tube([(0.10, -0.33, 0.035), (0.03, -0.20, 0.025), (0.0, 0, 0.0), (0.03, 0.20, 0.025), (0.10, 0.33, 0.035)], 0.019, body, 8, caps=True); [b.tube([(0.045, sy * 0.225, 0.027), (0.105, sy * 0.345, 0.036)], 0.021, rub, 8, caps=True) for sy in (-1, 1)]; [b.tube([(-0.01, sy * 0.22, 0.02), (0.05, sy * 0.33, 0.015)], 0.006, m.chrome, 5) for sy in (-1, 1)]
            b.tube([(0.02, -0.20, 0.03), (0.0, -0.24, 0.14), (0.02, -0.25, 0.20)], 0.006, m.chrome, 5)
            with b.at(x=0.02, y=-0.25, z=0.235, ry=-90): turn(b, [(0.0, -0.012), (0.048, -0.008), (0.050, 0.004), (0.044, 0.006)], m.chrome, 12); turn(b, [(0.044, 0.005), (0, 0.006)], m.clear, 12)
        # seat, carrier with a wicker basket, lights
        P.loft(b, [ring(x, z, w, h, 2.6) for x, z, w, h in ((0.10, 0.735, 0.05, 0.02), (0.13, 0.745, 0.085, 0.035), (0.30, 0.755, 0.125, 0.042), (0.42, 0.760, 0.13, 0.045), (0.46, 0.775, 0.13, 0.050), (0.70, 0.775, 0.12, 0.045), (0.76, 0.768, 0.08, 0.030))], tn); b.tube([(0.12, -0.10, 0.725), (0.44, -0.132, 0.725), (0.74, -0.10, 0.735)], 0.006, m.chrome, 5)
        with b.at(x=0.955, z=0.50, ry=80): turn(b, [(0.045, -0.02), (0.045, 0.02), (0.02, 0.035), (0, 0.036)], m.red, 10)
        plate_(b, _face_right(0.965, 0, 0.36), m, 0.22, 0.13); b.tube([(0.80, 0.06, 0.62), (1.0, 0.06, 0.70), (1.0, -0.06, 0.70), (0.80, -0.06, 0.62)], 0.008, m.chrome, 5)
        b.tube([(0.28, -0.16, 0.18), (0.70, -0.17, 0.16), (0.88, -0.17, 0.18)], [0.02, 0.04, 0.035], m.chrome, 8, caps=True); b.tube([(0.05, -0.08, 0.24), (0.10, -0.16, 0.0)], 0.012, m.steel, 6, caps=True); b.tube([(0.05, 0.08, 0.24), (0.10, 0.16, 0.0)], 0.012, m.steel, 6, caps=True); rbox(b, 0.25, 0.65, -0.06, 0.06, 0.16, 0.34, m.under, 0.02)
    b.extras = dict(kind='prop', wheels=[xf, xr], front='left'); return b


def _face_right(x, y, z): M4 = np.eye(4); M4[:3, 0], M4[:3, 1], M4[:3, 2], M4[:3, 3] = (0, 1, 0), (-1, 0, 0), (0, 0, 1), (x, y, z); return M4


def moped(name='moped_crate', seed=30):
    """Delivery moped with a wooden crate full of bread behind the seat, 1.8 m."""
    b = B(name, seed); m = M(); s = T.Set(); fr = P.carpaint('moped', '#b5301f', 0.0, None, None, 0.45, 0.30, 0.20, seed, 0.15, 0.6); r = 0.285; xf, xr = -0.62, 0.55; rub = P.plain('moped_black', '#232326', 0.6, 0.35, dirt=0.5); st = P.plain('moped_seat', '#26221f', 0.5, 0.45, 0.2)
    with b.at(rx=3):
        for x in (xf, xr): T.bike_wheel(b, x, r, r, s, s.steel, 22, 16, 0.066); T.arc_guard(b, x, r, r + 0.028, np.radians(np.linspace(25, 170, 10)) if x < 0 else np.radians(np.linspace(0, 165, 10)), fr, 0.046)
        for x in (xf, xr):
            with b.at(x=x, z=r, rx=90): turn(b, [(0.02, -0.06), (0.065, -0.045), (0.07, 0.0), (0.065, 0.045), (0.02, 0.06), (0, 0.062)], m.dull, 12)
        b.tube(spline([(-0.40, 0, 0.80), (-0.22, 0, 0.60), (0.0, 0, 0.44), (0.18, 0, 0.42)], 3), 0.032, fr, 8); b.tube([(0.10, 0, 0.42), (0.20, 0, 0.74)], 0.022, fr, 7); [b.tube([(0.16, sy * 0.05, 0.42), (0.40, sy * 0.075, 0.36), (xr, sy * 0.075, r)], 0.015, fr, 6) for sy in (-1, 1)]; [b.tube([(0.24, sy * 0.06, 0.70), (xr + 0.02, sy * 0.08, r + 0.05)], 0.017, m.chrome, 7) for sy in (-1, 1)]
        P.loft(b, [P.ring(x, 0, z, w, h, 2.3, 10) for x, z, w, h in ((-0.30, 0.71, 0.02, 0.03), (-0.26, 0.70, 0.075, 0.075), (-0.10, 0.665, 0.10, 0.095), (0.06, 0.64, 0.085, 0.075), (0.13, 0.63, 0.03, 0.03))], fr); turn_at(b, -0.17, 0, 0.775, [(0.03, 0), (0.03, 0.015), (0, 0.02)], m.chrome, 8)
        rbox(b, -0.10, 0.12, -0.075, 0.075, 0.24, 0.42, m.dull, 0.02); b.tube([(-0.22, 0, 0.36), (-0.08, 0, 0.34)], 0.055, m.dull, 9, caps=True); [b.tube([(-0.22 + 0.028 * i, 0, 0.36 - 0.004 * i), (-0.212 + 0.028 * i, 0, 0.36 - 0.004 * i)], 0.072, m.dull, 9, caps=True) for i in range(5)]
        with b.at(x=0.05, y=-0.078, z=0.33, rx=90): turn(b, [(0.07, 0), (0.065, 0.016), (0, 0.020)], m.chrome, 12)
        b.tube(spline([(-0.20, -0.03, 0.30), (-0.16, -0.09, 0.22), (0.05, -0.10, 0.19), (0.30, -0.11, 0.21)], 2), 0.014, m.chrome, 6); b.tube([(0.28, -0.11, 0.21), (0.80, -0.115, 0.27)], [0.027, 0.034], m.chrome, 8, caps=True)
        P.loft(b, [P.ring(x, 0, z, w, h, 2.6, 10) for x, z, w, h in ((0.02, 0.765, 0.04, 0.015), (0.06, 0.775, 0.07, 0.030), (0.18, 0.785, 0.115, 0.040), (0.30, 0.80, 0.12, 0.045), (0.35, 0.80, 0.09, 0.03))], st)
        # fork, lamp, handlebars
        [b.tube([(-0.395, sy * 0.06, 0.82), (xf + 0.02, sy * 0.062, r + 0.06), (xf, sy * 0.062, r)], [0.020, 0.017, 0.014], m.chrome, 7) for sy in (-1, 1)]; b.tube([(-0.40, 0, 0.72), (-0.365, 0, 0.94)], 0.024, fr, 8)
        b.tube(spline([(-0.17, -0.31, 1.02), (-0.27, -0.28, 1.03), (-0.36, -0.12, 0.96), (-0.36, 0.12, 0.96), (-0.27, 0.28, 1.03), (-0.17, 0.31, 1.02)], 3), 0.012, m.chrome, 6); [b.tube([(-0.16, sy * 0.313, 1.02), (-0.265, sy * 0.285, 1.03)], 0.018, rub, 7, caps=True) for sy in (-1, 1)]
        with b.at(x=-0.455, z=0.875, ry=-90): turn(b, [(0.02, -0.09), (0.06, -0.06), (0.074, 0.0), (0.070, 0.012)], m.chrome, 14); turn(b, [(0.070, 0.012), (0.035, 0.026), (0, 0.030)], m.head(0.070), 14)
        for sy in (-1, 1): b.tube([(-0.30, sy * 0.24, 1.02), (-0.29, sy * 0.28, 1.13)], 0.005, m.chrome, 4); 
        with b.at(x=-0.29, y=-0.29, z=1.17, ry=-90): turn(b, [(0.0, -0.012), (0.042, -0.008), (0.044, 0.004), (0, 0.005)], m.chrome, 12)
        # carrier with the crate
        [b.tube([(0.28, y, 0.72), (0.86, y, 0.72)], 0.009, m.dull, 5, caps=True) for y in (-0.11, 0.11)]; [b.tube([(0.74, y, 0.72), (xr + 0.02, y * 0.8, r + 0.02)], 0.008, m.dull, 5) for y in (-0.11, 0.11)]
        T.crate(b, 0.36, 0.92, -0.23, 0.23, 0.735, 0.27, s.crate, True, 0.011, 3); br = P.fruit('bread', '#c98a3e', '#a8652a', 0.55, spots=0.3, spot='#e8c890'); pap = P.plain('breadpaper', '#ece2cc', 0.9, 0.1)
        b.quad((0.38, -0.21, 0.80), (0.90, -0.21, 0.80), (0.90, 0.21, 0.80), (0.38, 0.21, 0.80), pap)
        for i in range(8): x = 0.42 + 0.063 * i; k = b.r.uniform(-0.02, 0.02); b.tube([(x, -0.17 + k, 0.965), (x + 0.004, -0.09 + k, 1.00 + 0.02 * (i % 2)), (x + 0.004, 0.09 + k, 1.00 + 0.02 * (i % 2)), (x, 0.17 + k, 0.965)], [0.012, 0.038, 0.038, 0.012], br, 7, caps=True)
        with b.at(x=0.90, z=0.66, ry=90): turn(b, [(0.035, -0.02), (0.035, 0.015), (0, 0.025)], m.red, 9)
        plate_(b, _face_right(0.92, 0, 0.56), m, 0.20, 0.12); b.tube([(0.10, -0.07, 0.26), (0.18, -0.20, 0.0)], 0.011, m.steel, 5, caps=True); [b.tube([(0.02, 0, 0.24), (0.02, sy * 0.17, 0.235)], 0.012, rub, 6, caps=True) for sy in (-1, 1)]
    b.extras = dict(kind='prop', wheels=[xf, xr], front='left'); return b


PROPS = {'pickup_loaded': pickup, 'refuse_lorry': lorry, 'scooter': scooter, 'moped_crate': moped}
