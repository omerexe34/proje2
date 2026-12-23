"""Vehicles of the street kit, second make: pressed sheet metal with a shoulder line and rolled wheel arches, thin door gaps, chrome window frames with their
rubber, tyres that fill the arch, steel rims with slots and hub caps, lamps with fluted glass, wipers, mirrors, clean plates. Invented models without badges.
They stand on z = 0, face to the LEFT (front end at -x, the end the camera sees) and are seen from the street side (y < 0)."""
import math
from contextlib import contextmanager
import numpy as np
import kit_street_autos as A
import kit_street_more as X
import kit_street_parts as P
import kit_street_things as T
import surf as S
from kit_street_autos import M, arch, bar, curve, floor, rack, smooth, turn_at
from kit_street_parts import C, Shell, canvas, circle, mix, offset, rbox, rpoly, rrect, sample, sat, sc, step, sweep, turn, write
from lettering import art
from shape import B


# ---------------------------------------------------------------------------------------------------- materials
def paint(name, color='#efeae0', tint=1.0, second=None, lines=None, form=None, dust=0.35, rough=0.11, seed=0, high=0.52, gap=0.0030, extra=None, decals=(), rust=0.0, film=0.06):
    """Lacquer on pressed sheet metal. lines: {face: [polyline, …]} = gaps between the panels, 6 mm wide with rolled edges; form: function (q, a, c, face) →
    height in metres (swages, ribs); second, extra, decals as in kit_street_parts.carpaint(). The gaps keep the paint mask: a tinted car has dark gaps, not pale ones."""
    base = C(color); pics = [(Shell.ID[d[0]] // 100, *d[1:5], art(d[5])) for d in decals]

    def f(q):
        s = seed * 41 + 9; fid = np.round(q.uv[:, 0] / 100).astype(int); a, v = q.uv[:, 0] - fid * 100, q.uv[:, 1]; big = q.fbm(1.1, 4, 0.6, s); mid = q.fbm(5, 4, 0.62, s + 1); fine = q.fbm(70, 3, 0.6, s + 2); c = np.broadcast_to(base, (q.n, 3)).astype(np.float32); pm = np.full(q.n, tint, np.float32); h = np.zeros(q.n, np.float32); ro = np.full(q.n, rough, np.float32)
        if second:
            for col, fn, tn in ([second] if not isinstance(second, list) else second): k = np.asarray(fn(q, a, v, fid), np.float32); c = mix(c, C(col), k); pm = pm * (1 - k) + tn * k
        c = sc(c, 0.985 + 0.03 * big); topf = step(q.NG[:, 2], 0.55, 0.95)
        if form is not None: h = h + np.asarray(form(q, a, v, fid), np.float32)
        if extra:
            for k, col, rel in extra(q, a, v, fid): c = mix(c, C(col), k); pm = pm * (1 - k); h = h + rel * k
        for fc, x0, x1, z0, z1, im in pics:
            k = np.nonzero((fid == fc) & (a > x0) & (a < x1) & (v > z0) & (v < z1))[0]
            if len(k): uu = (a[k] - x0) / (x1 - x0); t = sample(im, 1 - uu if fc in (2, 4) else uu, (v[k] - z0) / (z1 - z0), False, im.shape[1] / (x1 - x0) * 0.0035); w = np.zeros(q.n, np.float32); w[k] = t[:, 3] * step(mid[k] * 0.7 + fine[k] * 0.3, 0.86, 0.74); pc = c.copy(); pc[k] = t[:, :3]; c = mix(c, pc, w); pm = pm * (1 - w)
        _, d = P._lines(q.uv, lines, gap); g = step(d, gap * 1.5, gap * 0.55); c = sc(c, 1 - 0.16 * step(d, 0.022, 0.003)); c = mix(c, C('#0b0c0e'), g * 0.96); h = h - 0.0045 * step(d, gap * 2.4, gap * 0.5); ro = mix(ro, .97, g)
        if rust: t = q.fbm(7, 6, 0.66, s + 3) + q.edge * 0.12 + step(d, 0.03, 0.004) * 0.05 + step(q.z, 0.6, 0.22) * 0.10; t0 = 0.95 - 0.24 * rust; k = step(t, t0, t0 + 0.03); rc = mix(C('#4e2715'), C('#9c5428'), step(fine, 0.35, 0.65)); c = mix(c, c * C('#c08a5c'), step(t, t0 - 0.06, t0) * 0.6); c = mix(c, rc, k); pm = pm * (1 - k); ro = np.maximum(ro, k * 0.9)
        run = step(q.fbm((16, 16, 0.9), 4, 0.6, s + 5), 0.54, 0.76) * (1 - topf) * step(q.z, high * 1.9, high * 0.6); splash = step(q.z + (big - .5) * 0.34 + (mid - .5) * 0.16, high, 0.17)
        k = np.clip(dust * (0.92 * splash ** 1.4 + 0.16 * run) + film * topf * (0.4 + 1.2 * step(big * .6 + mid * .4, .42, .66)) + q.ao * 0.25 * dust, 0, 0.80) * (1 - 0.8 * g); c = mix(c, sc(mix(C('#9a8a72'), C('#7d6c56'), fine), 0.85 + 0.3 * mid), k); pm = pm * (1 - 0.9 * k); ro = ro + k * 0.6; return dict(c=c, h=h, paint=pm, rough=np.clip(ro, 0.06, 0.95))
    m = S.Mat(name, f, avg=base * 0.85, rough=rough, spec=0.80, coat=0.62); m.clear = 1.0; return m


def tyre_mat(name='carcass', blocks=58, r=0.29):
    """Tyre, uv from tyre(): u = turns, v = metres along the profile from the inner bead. Block tread with a middle groove, ribs on the shoulder, a raised ring and dust on the wall."""
    def f(q):
        v = q.uv[:, 1]; u = q.uv[:, 0]; n = q.fbm(8, 4, 0.6, 3); fi = q.fbm(160, 2, .5, 4); tr = np.abs(q.N[:, 1]) < .62; a = (u * blocks + .25 * np.sin(v * 200)) % 1; k = tr * np.maximum(step(np.minimum(a, 1 - a), .10, .05), step(np.abs((v * 34) % 1 - .5), .07, .03)); wall = ~tr; rib = wall * step(np.abs((u * blocks * 2) % 1 - .5), .20, .30) * step(np.abs(q.N[:, 1]), .97, .90); ring = wall * step(np.abs(np.abs(q.P[:, 1] * 0 + ((q.uv[:, 1] * 118) % 1)) - .5), .06, .02)
        c = sc(np.broadcast_to(C('#26272a'), (q.n, 3)), (.88 + .24 * n) * (1 - .55 * k) * (1 - .18 * rib) * (.96 + .08 * fi)); d = np.clip(step(q.fbm(3.0, 5, .62, 5), .42, .74) * .55 + step(q.z, .16, .0) * .7 + tr * .35 * (1 - k), 0, 1) * .42; c = mix(c, C('#8a7a64'), d); return dict(c=c, h=-.005 * k - .0012 * rib + .0008 * ring, paint=0.0, rough=np.clip(.66 + .25 * d, 0, .95))
    m = S.Mat(name, f, avg='#2a2a2c', rough=0.66, spec=0.35); m.dens = 0.9; return m


def rim_mat(name, color='#c9c8c2', slots=12, v0=0.055, v1=0.085, tint=0.0):
    """Pressed steel wheel, uv from turn(): long slots in the dish (v = metres along the profile), brake dust, a clean rolled edge."""
    base = C(color)

    def f(q):
        v = q.uv[:, 1]; a = (q.uv[:, 0] * slots) % 1; n = q.fbm(9, 4, .6, 2); w = (v - (v0 + v1) / 2) / ((v1 - v0) / 2); e = np.hypot(np.maximum(np.abs(a - .5) - .16, 0) / .10, w); k = step(e, 1.0, .72) if slots else np.zeros(q.n, np.float32); rim_ = step(e, 1.5, 1.05) * (1 - k); c = sc(np.broadcast_to(base, (q.n, 3)), .90 + .16 * n); c = mix(c, C('#0c0c0e'), k); d = np.clip(q.ao * .75 + step(n, .55, .8) * .35 + step(v, .035, .06) * .22, 0, 1) * .62; c = mix(c, C('#54473a') * .9, d * (1 - k)); return dict(c=c, h=-.006 * k + .0014 * rim_, paint=tint * (1 - k) * (1 - d), rough=np.clip(.26 + .45 * d + .5 * k, 0, .95))
    return S.Mat(name, f, avg=base * .75, rough=.26, spec=.9, coat=.3)


def lensm(name, color, lit=0.0, ribs=0.010, deep=0.42):
    """Moulded lamp glass: ribs, a mirror behind that is bright above and dark below, a darker edge. uv 0..1 over the lamp (pane) or from turn()."""
    base = C(color)

    def f(q):
        rib = .5 + .5 * np.cos(q.P[:, 1] * 2 * math.pi / ribs); rb2 = .5 + .5 * np.cos(q.z * 2 * math.pi / (ribs * 1.6)); n = q.fbm(9, 3, .6, 3); v = np.clip(q.uv[:, 1], 0, 1); k = (deep + (1 - deep) * (.55 * rib + .45 * rb2)) * (.62 + .6 * step(v, 0.0, .8)) * (.88 + .24 * n); c = sc(np.broadcast_to(base, (q.n, 3)), k); c = mix(c, base * .30, step(q.ao, .25, .9) * .6); return dict(c=c, h=.0007 * rib + .0004 * rb2, paint=0.0, rough=.07, emit=sc(np.broadcast_to(base * .10, (q.n, 3)), k) + (np.broadcast_to(base * lit, (q.n, 3)) if lit else 0))
    m = S.Mat(name, f, avg=base * .7, rough=.07, spec=.8, coat=1.0); m.dens = 1.5; return m


class K(M):
    """Materials that all vehicles share (second make)."""
    def __init__(k, tag=''):
        M.__init__(k); k.chrome = P.shine('chrome2', '#8d9296', 0.055, 7.6, 0.20); k.dull = P.shine('alu2', '#7d8184', 0.24, 5.0, 0.4); k.seal = P.plain('seal2', '#131417', 0.42, 0.45, vary=0.06, dirt=0.25); k.seal.dens = 1.0; k.black = P.plain('blackpart2', '#17181b', 0.40, 0.45, vary=0.08, dirt=0.35); k.black.dens = 0.9; k.tyre = tyre_mat(); k.red = lensm('tail2', '#c0141a'); k.amber = lensm('amber2', '#ee7d12'); k.clear = lensm('reverse2', '#e6e9ea', ribs=.014, deep=.6); k.rub = P.plain('bumprub', '#1a1b1e', 0.6, 0.35, vary=0.08)


# ---------------------------------------------------------------------------------------------------- parts
def tyre(b, r, w, m, f=0.66, n=36):
    """Tyre with round shoulders and a bulging wall; its outer face lies at z = 0 (local), w deep."""
    turn(b, [(r * f, -w + .012), (r * .86, -w - .002), (r * .955, -w + .010), (r * .992, -w + .026), (r, -w * .62), (r, -w * .38), (r * .992, -.026), (r * .955, -.009), (r * .87, .003), (r * .77, .002), (r * (f + .025), -.006), (r * f, -.018)], m, n)


def wheel(b, x, y, r, w, k, rim, style='cap', steer=0.0, n=36, far=None):
    """Wheel with its outer face at y: tyre, rolled rim edge, dish with slots, hub cap or nuts. far: also a plain one on the other side with its outer face there."""
    f = .665
    with b.at(x=x, y=y, z=r, rot=steer), b.at(rx=90):
        tyre(b, r, w, k.tyre, f, n)
        if style == 'cap':
            turn(b, [(r * f, -.016), (r * (f - .012), -.001), (r * (f - .040), -.002), (r * (f - .062), -.016), (r * (f - .115), -.036), (r * .47, -.034), (r * .415, -.022)], rim, n); turn(b, [(r * .425, -.026), (r * .420, -.010), (r * .375, .002), (r * .30, .010), (r * .24, .0125), (r * .225, .010), (r * .19, .016), (r * .10, .023), (0, .025)], k.chrome, 24)
        elif style == 'moon': turn(b, [(r * f, -.016), (r * (f - .015), -.001), (r * (f - .045), .000), (r * (f - .06), -.006), (r * .50, .006), (r * .30, .020), (r * .12, .027), (0, .028)], k.chrome, n)
        else:                                                                  # bare wheel of a van or lorry
            turn(b, [(r * f, -.016), (r * (f - .012), -.001), (r * (f - .040), -.003), (r * (f - .065), -.018), (r * (f - .125), -.058), (r * .43, -.062), (r * .33, -.034), (r * .205, -.030)], rim, n); turn(b, [(r * .205, -.030), (r * .200, .010), (r * .165, .024), (r * .06, .028), (0, .028)], k.black if style == 'dark' else k.dull, 20)
            for i in range(6): a = 2 * math.pi * i / 6 + .3; turn_at(b, r * .265 * math.cos(a), r * .265 * math.sin(a), -.036, [(.0125, 0), (.0125, .012), (.009, .016), (0, .017)], k.dull, 6)
    if far is not None:
        with b.at(x=x, y=far, z=r, rot=180 + steer), b.at(rx=90): turn(b, [(r * f, -w + .012), (r * .93, -w), (r, -w + .03), (r, -.03), (r * .95, 0), (r * f, -.01), (0, -.02)], k.tyre, 22)
        with b.at(x=x, y=far, z=r, rot=steer), b.at(rx=90): turn(b, [(r * .955, -w * .02), (r * f, .0), (r * .5, -.05), (0, -.05)], k.under, 18)


def arches(b, sh, faces, k, body, flare=0.013, wide=0.070, deep=0.24):
    """Rolled edge of the wheel openings, swelling softly out of the side, and the dark box behind."""
    for L in faces:
        sh.ring('f', L[::-1], [(wide, -.001), (wide * .70, flare * .35), (wide * .42, flare * .82), (.010, flare), (.002, flare * .85), (-.002, 0.0), (-.002, -.018)], body, False); sh.ring('f', L[::-1], [(-.002, -.018), (0.0, -deep)], k.under, False); b.face([sh.pt('f', x, z, -deep + .004) for x, z in L[::-1]], k.under, None, .5)


def cab(*a, **kw):
    """Vehicle glass that is glass: the inside a good deal darker than the street, the street mirrored on it."""
    m = _cabin(*a, **kw); f0 = m.f

    def f(q): s = f0(q); s['c'] = s['c'] * .62; s['emit'] = s['emit'] * (.40 if not P.night() else .8); return s
    m.f = f; m.spec = 1.25; m.dens = 1.15; m.name += '_2'; return m


_cabin = P.cabin


def pane(sh, f, P_, glass, k, grid=None, chrome=True, lip=0.007, depth=0.010, wide=0.010):
    """Window: narrow chrome frame, its rubber, the glass a finger's width below."""
    if chrome: sh.ring(f, P_, [(lip + wide, 0.0), (lip + wide * .75, .0065), (lip + wide * .25, .0070), (lip, .003)], k.chrome); sh.ring(f, P_, [(lip + .001, .004), (.002, .004), (-.004, -depth)], k.seal)
    else: sh.ring(f, P_, [(lip + .008, 0.0), (lip + .004, .006), (.0, .005), (-.004, -depth)], k.seal)
    sh.pane(f, offset(P_, -.0035), depth, glass, .5, grid)


def lamp(b, M4, r, k, glass=None, bezel=None, n=26, hood=0.0):
    """Round lamp: rolled chrome ring, the glass bulges out of it. glass None = headlamp."""
    g = k.head(r) if glass is None else glass; g.dens = 1.6
    with b.at(m=M4), b.at(rx=90): turn(b, [(r * 1.26, -.006), (r * 1.245, .010 + hood), (r * 1.17, .020 + hood), (r * 1.07, .020 + hood * .7), (r * 1.00, .008)], bezel or k.chrome, n); turn(b, [(r * 1.0, .008), (r * .80, .019), (r * .50, .028), (r * .22, .032), (0, .033)], g, n)


def lampbox(sh, f, q, k, glass, up=0.012, chrome=True):
    """Lamp with straight edges in a chrome frame: the glass stands out a little and is rounded at its edge."""
    if chrome: sh.ring(f, q, [(.013, 0.0), (.011, .009), (.002, .011), (0, .004)], k.chrome)
    sh.ring(f, q, [(0, .002), (-.004, up * .85), (-.012, up)], glass); sh.pane(f, offset(q, -.012), -up, glass)


def number(b, M4, k, w=0.44, h=0.10, name='plate2'):
    """Number plate: raised black frame, the name of the game instead of a number, two screws."""
    im = canvas(880, 200, '#f4f2ec'); d = T.P_draw(im); d.rounded_rectangle([5, 5, 874, 194], 22, outline='#17181b', width=9); d.rectangle([12, 12, 96, 187], fill='#23479a'); write(im, 'DİK İNİŞ', (490, 106), 158, '#17181b', 'BarlowCondensed-700', spacing=12, max_width=700); [d.ellipse([x - 9, 91, x + 9, 109], fill='#8b8d90') for x in (120, 852)]; t = P.printed(name, im, 0.10, 0.30, 0.4); t.dens = 2.4
    with b.at(m=M4): P.plate(b, -w / 2, w / 2, -h / 2, h / 2, -.020, t, .014, k.black)


def grip(b, sh, f, a, c, k, w=0.125):
    """Door handle: chrome pull over a pressed hollow, with its lock."""
    with b.at(m=sh.mat(f, a, c)): b.tube([(-w / 2, .002, 0), (-w / 2 + .012, -.024, 0), (-w * .2, -.031, 0), (w * .3, -.029, 0), (w / 2 - .010, -.022, 0), (w / 2, .002, 0)], .0085, k.chrome, 7); turn_at_y(b, w / 2 + .022, -.0005, -.002, [(.010, 0), (.010, .005), (.007, .007), (0, .007)], k.chrome, 10)


def turn_at_y(b, x, y, z, prof, mat, n=8):
    with b.at(x=x, y=y, z=z), b.at(rx=90): turn(b, prof, mat, n)


def wiper(b, sh, y0, y1, zb, zt, k, f='l'):
    """Arm and blade of a wiper on the windscreen."""
    p = lambda y, z, o: np.array(sh.pt(f, y, z, o)); b.tube([p(y0, zb - .012, .012), p(y0 + (y1 - y0) * .12, zb + .035, .022), p((y0 + y1) / 2, (zb + zt) / 2 - .02, .018)], .0055, k.dull, 5, caps=True); d = .30; A, D = (y0 + (y1 - y0) * d, zb + (zt - zb) * (d - .16)), (y1, zt); b.tube([p(*A, .006), p((A[0] + D[0]) / 2, (A[1] + D[1]) / 2, .007), p(*D, .006)], .0048, k.seal, 4, caps=True)


def outside_mirror(b, M4, k, r=0.058, style='round', side=1, col=None):
    """Mirror on the door: a chrome head on a bent stalk."""
    with b.at(m=M4):
        b.tube([(0, .006, 0), (-.004, -.030, .030), (-.004, -.072, .062)], .0062, k.chrome, 7); turn_at_y(b, 0, .001, 0, [(.017, 0), (.015, .005), (.007, .008)], k.chrome, 12)
        if style == 'round':
            with b.at(x=0, y=-.108, z=.074), b.at(ry=-86): turn(b, [(0, -.030), (r * .55, -.024), (r * .88, -.010), (r, .002), (r * .985, .008), (r * .93, .009)], col or k.chrome, 22); turn(b, [(r * .93, .008), (0, .0085)], k.chrome, 22)
        else: rbox(b, -.030, .012, -.175, -.040, .020, .125, col or k.black, .014); b.quad((.0125, -.166, .028), (.0125, -.049, .028), (.0125, -.049, .117), (.0125, -.166, .117), k.chrome)


def blade(b, sh, z, out, ya, end, k, h=0.052, rubber=True, m=5, mat=None):
    """Bumper: a pressed chrome blade around the corner with a rubber strip in its middle."""
    pr = [(-.020, -h * .92), (.004, -h), (.016, -h * .80), (.024, -h * .30), (.024, h * .30), (.016, h * .80), (.004, h), (-.020, h * .92)]; q = sh.around(z, out, ya, end, m); sweep(b, q, pr, mat or k.chrome)
    if rubber: q = sh.around(z, out + .023, ya + (.02 if end == 'l' else -.02), end, m); sweep(b, q, [(-.004, -.015), (.007, -.012), (.009, 0), (.007, .012), (-.004, .015)], k.rub, caps=False)


def horn(b, M4, k, h=0.085, w=0.024, mat=None):
    """Upright of a bumper."""
    with b.at(m=M4): P.skin(b, [[(x, y, z) for x, y in ((-w, .02), (-w, -.030 * q), (-w * .6, -.048 * q), (0, -.054 * q), (w * .6, -.048 * q), (w, -.030 * q), (w, .02))] for z, q in ((-h, .55), (-h * .8, .95), (0, 1.05), (h * .8, .95), (h, .55))], mat or k.chrome); b.face([(-w, .02, h), (w, .02, h)][::-1] + [(-w * .6, -.026, h), (w * .6, -.026, h)], mat or k.chrome)


def strip(sh, f, pts, w, h, mat, lo=0.0, dense=0.24):
    """Trim that follows the body: rounded, w wide, h proud."""
    p = np.asarray(pts, float); q = [p[0]]
    for a, c in zip(p[:-1], p[1:]): n = max(1, int(math.ceil(np.linalg.norm(c - a) / dense - 1e-6))); q += [a + (c - a) * i / n for i in range(1, n + 1)]
    sh.ring(f, np.array(q), [(w / 2, lo), (w * .36, h * .8), (0, h), (-w * .36, h * .8), (-w / 2, lo)], mat, False)


# ---------------------------------------------------------------------------------------------------- saloon and taxi
def saloon(name='car_saloon', taxi=False, seed=21):
    """Family saloon of about 1970, 4.16 m: two round lamps in a chrome grille, a shoulder line from lamp to lamp, thin pillars with a rain gutter; roof rack with a
    suitcase and a rolled rug. The taxi is the same car in yellow with a chequered band and a lamp on the roof."""
    b = B(name, seed); k = K(); r = .292; xf, xr = -1.27, 1.20; L = 2.08; W = .80; zb = .90; z00 = .225

    def tub(x, y, z):
        e = y / W; fr, re = smooth(-x, 1.25, L), smooth(x, 1.25, L); tp = curve(x, (-L, .772), (-1.88, .806), (-1.45, .850), (-.93, .896), (0, .905), (1.05, .905), (1.55, .892), (1.92, .868), (L, .842)); sd = curve(z, (z00, .900), (.30, .942), (.40, .976), (.52, .994), (.64, 1.0), (.765, .996), (.80, .984), (.845, .952), (zb, .915)); pl = 1 - .062 * smooth(-x, .9, L) - .055 * smooth(x, 1.0, L)
        z2 = z if z < .5 else .5 + (z - .5) * (tp - .5) / (zb - .5); z2 += .026 * (1 - e * e) * smooth(z, .78, zb) + .045 * (fr + re) * (1 - smooth(z, z00, .42)); x2 = x - .055 * fr * (1 - e * e) + .040 * re * (1 - e * e) - (z - .5) * .05 * fr - (z - .5) * .06 * re + .030 * (fr - re) * (1 - smooth(z, z00, .44)); return (x2, y * sd * pl, z2)
    fa, ha = arch(xf, r + .012, .345, z00, 17); ra, hr = arch(xr, r + .012, .345, z00, 17, flat=.602); d0, d1, d2 = -.76, .185, .955; Q = lambda a, c, x0, x1, z0, z1: step(np.minimum(np.minimum(a - x0, x1 - a), np.minimum(c - z0, z1 - c)), 0, .008)
    lines = dict(f=[[(d0, .95), (d0 + .005, .62), (d0 + .03, .315), (d1, .315), (d1, .95)], [(d1, .315), (.80, .315), (.835, .47), (.93, .635), (d2, .95)], [(1.52, .690), (1.655, .690), (1.655, .800), (1.52, .800), (1.52, .690)]], t=[[(-1.97, -.655), (-.945, -.690), (-.945, .690), (-1.97, .655)], [(1.99, -.64), (1.36, -.66), (1.36, .66), (1.99, .64)]], r=[[(-.60, .95), (-.60, .470), (.60, .470), (.60, .95)]], l=[[(-.9, .775), (.9, .775)], [(-.62, .335), (.62, .335)]])
    form = lambda q, a, c, f: ((f == 0) * (.0045 * step(c, .468, .452) * step(c, .30, .33) + .003 * np.exp(-((c - .325) / .012) ** 2) * (np.abs(a) < .8))).astype(np.float32) + ((f == 1) * (a < -.95) * .006 * (np.exp(-((np.abs(q.P[:, 1]) - .30) / .018) ** 2))).astype(np.float32)
    if taxi:
        sq = lambda q, a, c, f: ((f == 0) & (np.abs(c - .545) < .046) & ((np.floor(a / .046) + np.floor((c - .499) / .046)) % 2 > 0)).astype(np.float32) * step(np.abs(a - .10), .93, .928); wt = lambda q, a, c, f: ((f == 0) & (np.abs(c - .545) < .046)).astype(np.float32) * step(np.abs(a - .10), .93, .928); body = paint('taxi2', '#f4ae12', 0.0, [('#efeae0', wt, 0), ('#141416', sq, 0)], lines, form, .30, .10, seed); col = '#f4ae12'
    else: body = paint('saloon2', '#efeae0', 1.0, None, lines, form, .34, .11, seed); col = '#efeae0'
    tn = 0.0 if taxi else 1.0
    sh = Shell(b, (-L, L), (-W, W), (z00, zb), .115, .13, .050, tub, xs=[-L + .115, -1.80, -1.62, -1.44, -1.27, -1.08, -.92, -.76, -.5, -.2, .1, .4, .68, .9, 1.05, 1.2, 1.36, 1.54, 1.74, L - .115], ny=8, zs=[z00, .285, .36, .45, .55, .65, .745, .782, .812, zb - .050], m=4)
    grille = rrect(-.735, .735, .565, .762, .055, 4); sh.face('f', body, [ha, hr]); sh.face('t', body, only=[(-3, -.80), (1.0, 3)]); sh.face('l', body, [grille]); sh.face('r', body); sh.rounds(body); sh.face('b', body); arches(b, sh, (fa, ra), k, body)
    # face: the grille reaches from lamp to lamp
    sh.ring('l', grille, [(.020, -.001), (.017, .012), (.006, .015), (0, .010), (-.003, -.022)], k.chrome); sh.pane('l', grille, .022, k.black, .5, (8, 2))
    for i in range(7): strip(sh, 'l', [(-.440, .588 + i * .0252), (.440, .588 + i * .0252)], .0105, .003, k.chrome, -.018, .22)
    strip(sh, 'l', [(-.0, .567), (-.0, .760)], .030, .008, k.chrome, -.018); [strip(sh, 'l', [(y, .567), (y, .760)], .012, .006, k.chrome, -.018) for y in (-.452, .452)]
    for y in (-.590, .590): lamp(b, sh.mat('l', y, .664, -.006), .084, k); lampbox(sh, 'l', rrect(y - .070, y + .070, .372, .418, .014, 3), k, k.amber, .010)
    # tail
    for y in (-1, 1):
        q = rrect(y * .640 - .070, y * .640 + .070, .560, .790, .022, 3); lampbox(sh, 'r', q, k, k.red, .014); sh.pane('r', rrect(y * .640 - .054, y * .640 + .054, .572, .622, .010, 3), -.0165, k.clear); sh.pane('r', rrect(y * .640 - .054, y * .640 + .054, .728, .778, .010, 3), -.0165, k.amber); strip(sh, 'r', [(y * .640 - .054, .675), (y * .640 + .054, .675)], .006, .018, k.chrome, .012)
    number(b, sh.mat('r', 0, .640), k); number(b, sh.mat('l', 0, .455, .040), k, .40, .090); strip(sh, 'r', [(-.30, .712), (.30, .712)], .026, .020, k.chrome); turn_at_y2(b, sh.mat('r', 0, .765), [(.016, 0), (.014, .007), (0, .009)], k.chrome, 14)
    for end, ya, z in (('l', -1.665, .452), ('r', 1.62, .452)): blade(b, sh, z, .050, ya, end, k, .047); [horn(b, sh.mat(end, y, z, .066), k, .080) for y in (-.33, .33)]
    # chrome lines, handles, mirror, gutter
    for a, c in ((-1.93, -1.625), (-.915, .845), (1.555, 1.94)): strip(sh, 'f', [(a, .640), (c, .640)], .018, .008, k.chrome)
    strip(sh, 'f', [(-.90, .268), (.835, .268)], .030, .007, k.dull); strip(sh, 't', [(-1.93, 0.0), (-.99, 0.0)][::-1], .016, .009, k.chrome); [grip(b, sh, 'f', a, .775, k) for a in (.075, .840)]
    for i in range(9): strip(sh, 't', [(-.915, -.36 + .09 * i - .034), (-.915, -.36 + .09 * i + .034)], .010, .002, k.black, -.003)
    outside_mirror(b, sh.mat('f', -.640, .838), k); b.tube([sh.pt('b', -.99, .86, .0), sh.pt('b', -.985, .92, .004), np.array(sh.pt('b', -.96, .92, .004)) + (0, 0, .62)], .0032, k.chrome, 4); floor(b, -1.85, 1.85, .50, .25, k); b.tube([(1.55, -.38, .225), (2.02, -.38, .225), (2.10, -.38, .215)], .021, k.dull, 9)
    # greenhouse
    x0, x1, z0, z1 = -.925, 1.250, .868, 1.392; xm = .16; gw = .722

    def house(x, y, z):
        t = (z - z0) / (z1 - z0); u = (x - xm) / (xm - x0) if x < xm else (x - xm) / (x1 - xm); q = 1 - (y / gw) ** 2; x2 = x - t * u * (.50 if x < xm else .50) + (-.050 if x < xm else .055) * q * abs(u) ** 4 - (.02 * u * t * (1 - t) * 2); return (x2, y * (1 - .110 * t - .085 * t * t), z + t * t * (.034 * q + .022 * (1 - min(1, abs(u)) ** 2)))
    gh = Shell(b, (x0, x1), (-gw, gw), (z0, z1), .095, .085, .060, house, xs=[x0 + .095, -.62, -.36, -.1, .16, .42, .70, .95, x1 - .095], ny=8, zs=[z0, .95, 1.06, 1.18, 1.27, z1 - .060], m=4)
    w1 = rpoly([(-.735, .912), (.118, .912), (.118, 1.305), (-.735, 1.305)], [.022, .022, .032, .034], 3); w2 = rpoly([(.252, .912), (.995, .912), (.965, 1.305), (.252, 1.305)], [.022, .045, .070, .032], 4); ws = rrect(-.610, .610, .928, 1.318, .060, 4); rw = rrect(-.585, .585, .950, 1.308, .070, 4)
    gl = dict(f=[[(-.785, .86), (-.785, 1.327), (d2 + .055, 1.327), (d2 + .085, .86)], [(d1, .86), (d1, 1.327)]]); vent = lambda q, a, c, f: [((f == 0) * (a > 1.045) * (a < 1.125) * step(np.abs((c - 1.0) / .022 % 1 - .5), .24, .16) * step(np.abs(c - 1.077), .078, .075) * .95, '#0d0e10', -.004)]
    top = paint('taxi2_top' if taxi else 'saloon2_top', col, tn, None, gl, None, .10, .10, seed + 1, .3, extra=vent, film=.07); glass = cab('saloon2_glass', .66, .90, 1.37, seats=[(-.02, -.60, -.09, 1.10, .16), (-.02, .09, .60, 1.10, .16), (.80, -.58, .58, 1.06, .18)], wheel=(-.40, -.34, .99, .19), far=((-.66, .10), (.24, .92)), seat='#6e3526' if not taxi else '#2e2c2b', ends=(-.66, 1.12))
    gh.face('f', top, [w1, w2]); gh.face('l', top, [ws]); gh.face('r', top, [rw]); gh.face('t', top); gh.rounds(top); gh.face('b', top)
    for q in (w1, w2): pane(gh, 'f', q, glass, k)
    pane(gh, 'l', ws, glass, k, (6, 3), wide=.013); pane(gh, 'r', rw, glass, k, (6, 3), wide=.013); b.tube([gh.pt('f', -.505, .912, -.004), gh.pt('f', -.505, 1.10, -.004), gh.pt('f', -.505, 1.305, -.004)], .0070, k.chrome, 6); strip(gh, 'f', [(-.83, .886), (1.13, .886)], .020, .008, k.chrome)
    gx = [(x0 + .098, .92), (x0 + .098, 1.10), (x0 + .098, 1.30), (x0 + .120, 1.338), (x0 + .18, 1.352), (x1 - .20, 1.352), (x1 - .125, 1.338), (x1 - .098, 1.30), (x1 - .098, 1.10), (x1 - .098, .92)]; strip(gh, 'f', gx, .012, .011, k.chrome)
    for y0, y1 in ((-.10, -.55), (.43, .00)): wiper(b, gh, y0, y1, .925, 1.13, k)
    with b.at(m=gh.mat('l', 0, 1.285, -.05)): rbox(b, -.085, .085, .0, .02, -.022, .022, k.black, .008)
    if taxi:
        z = house(.02, 0, z1)[2]; im = canvas(640, 208, '#ffd23a'); d = T.P_draw(im); d.rounded_rectangle([8, 8, 631, 199], 26, outline='#141416', width=8); write(im, 'TAKSİ', (320, 110), 180, '#141416', spacing=10); lit = 1.0 if P.night() else 0.0; sg = P.printed('taxisign2', im, .06, .22, .8, 1.6 * lit); sg.dens = 2.5; sd = P.plain('taxibox2', '#ffcf35', .22, .5, .8, emit=1.2 * lit)
        with b.at(x=.05, z=z - .005): P.beam(b, (0, -.50, .016), (0, .50, .016), .060, .020, k.black); [rbox(b, -.035, .035, y - .03, y + .03, -.03, .03, k.black, .008) for y in (-.47, .47)]; P.skin(b, [[(x, y, h) for y in np.linspace(-.235, .235, 5)] for x, h in ((-.058, .026), (-.056, .13), (-.046, .172), (-.02, .188), (.02, .188), (.046, .172), (.056, .13), (.058, .026))], sd, flip=True); [b.face([(-.058, y, .026), (.058, y, .026), (.056, y, .13), (.046, y, .172), (.02, y, .188), (-.02, y, .188), (-.046, y, .172), (-.056, y, .13)][::1 if y < 0 else -1], sd) for y in (-.235, .235)]
        for s in (-1, 1): q = [(.05 + s * .0590, -.205, z + .034), (.05 + s * .0590, .205, z + .034), (.05 + s * .0575, .205, z + .124), (.05 + s * .0575, -.205, z + .124)]; b.face(q[::-1] if s < 0 else q, sg, ([(1, 0), (0, 0), (0, 1), (1, 1)][::-1] if s < 0 else [(0, 0), (1, 0), (1, 1), (0, 1)]))
    else: rack(b, k, house, z1, seed)
    rim = rim_mat('rim_saloon2', '#cfccc3', 12, .062, .088)
    for x, st in ((xf, 7), (xr, 0)): wheel(b, x, -.762, r, .165, k, rim, 'cap', st, far=.762)
    b.extras = dict(kind='vehicle', wheels=[xf, xr], front='left'); return b


def turn_at_y2(b, M4, prof, mat, n):
    with b.at(m=M4), b.at(rx=90): turn(b, prof, mat, n)


def taxi(): return saloon('car_taxi', True, 22)


# ---------------------------------------------------------------------------------------------------- the other vehicles: their builders with the parts of this file
def finer(a, most):
    """Grid lines of a shell, long steps divided."""
    if a is None: return None
    o = [a[0]]
    for p, q in zip(a[:-1], a[1:]): n = max(1, int(math.ceil((q - p) / most - 1e-6))); o += [p + (q - p) * i / n for i in range(1, n + 1)]
    return o


_init, _ridge = Shell.__init__, Shell.ridge


def _shell(s, b, x, y, z, rx, ry, rz, warp=None, nx=10, ny=6, nz=5, xs=None, ys=None, zs=None, m=3):
    _init(s, b, x, y, z, rx, ry, rz, warp, nx, max(8, ny), nz, finer(xs, .30), finer(ys, .25), finer(zs, .17), max(m, 5)); g = object.__new__(Shell); g.__dict__.update(s.__dict__); g.xs = np.array(xs) if xs is not None else s.xs; g.ys = s.ys; g.m = m; s.old = g


@contextmanager
def pressed():
    """Vehicles of kit_street_autos and kit_street_more built here get finer sheet metal, the paint, glass, wheels, lamps, plates and handles of this file. The line on which a roof
    is ridden (ridge) stays exactly as it was."""
    obj = lambda c: type('k', (), dict(chrome=c))
    new = dict(M=K, wheel=lambda b, x, y, r, w, m, style='cap', steer=0.0, rim=None, n=22, side=-1: wheel(b, x, y - (.030 if side < 0 else 0), r, w, m, rim or rim_mat('rim_plain', '#b9bbba'), style, steer, 32),
               arches=lambda b, sh, faces, m, body, lip=.012, deep=.26: arches(b, sh, faces, m, body, .012, .060, deep), round_lamp=lambda b, M4, r, m, glass, depth=.05, bezel=None, n=16: lamp(b, M4, r, m, None if glass is m.lamp else glass, bezel, 26 if r > .05 else 16),
               plate_=lambda b, M4, m, w=.46, h=.10: number(b, M4, m, w, h), bar=lambda b, sh, f, pts, w, h, mat, lo=0.0: strip(sh, f, pts, w, h, mat, lo, .4), handle=lambda b, sh, f, a, c, m, w=.13: grip(b, sh, f, a, c, obj(m)), rimdisc=lambda name, color='#b9bbba', slots=10, *a, **q: rim_mat(name + '_2', color, 12))
    keep = [(o, n, getattr(o, n)) for o in (A, X) for n in new if hasattr(o, n)] + [(P, 'carpaint', P.carpaint), (P, 'cabin', P.cabin), (Shell, '__init__', Shell.__init__), (Shell, 'ridge', Shell.ridge), (Shell, 'window', Shell.window)]
    for o, n, _ in keep[:-5]: setattr(o, n, new[n])
    P.carpaint = lambda name, color='#efeae0', tint=1.0, second=None, lines=None, dust=.5, rust=0.0, rough=.2, seed=0, low=.22, high=.7, fade=.25, gap=.0095, extra=None, decals=(): paint(name + '_2', color, tint, second, lines, None, dust * .75, min(rough, .13), seed, high * .9, .0032, extra, decals, rust * .5); P.cabin = cab
    Shell.__init__ = _shell; Shell.ridge = lambda s, deg=50: _ridge(s.old, deg); Shell.window = lambda s, f, P_, mat, seal, depth=.028, lip=.014, up=.008, grid=None, rnd=.5, chrome=None: pane(s, f, P_, mat, type('k', (), dict(chrome=chrome, seal=seal)), grid, bool(chrome))
    try: yield
    finally:
        for o, n, v in keep: setattr(o, n, v)


def _again(f):
    def g(*a, **q):
        with pressed(): return f(*a, **q)
    g.__name__ = f.__name__; g.__doc__ = f.__doc__; return g


citycar, van, minibus, tram, pickup, refuse = (_again(f) for f in (A.citycar, A.van, A.minibus, A.tram, X.pickup, X.PROPS['refuse_lorry']))
PROPS = {'car_saloon': saloon, 'car_taxi': taxi, 'car_city': citycar, 'van_delivery': van, 'minibus': minibus, 'tram_old': tram, 'pickup_loaded': pickup, 'refuse_lorry': refuse}
