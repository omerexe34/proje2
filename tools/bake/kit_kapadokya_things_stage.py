"""Kit "kapadokya_things", part 2: the wooden stage that hangs under a giant balloon, the balloon that is just being filled, a basket on the ground.

The stage: the rider comes from the lane at y = +3.95 and flies in from there, so nothing stands on that side. Three ribs of bent wood rise on the far
side, bend over the deck and carry it at six ropes; between them the rail, a string of lamps and pennants."""
import math
import numpy as np
import kit_kapadokya_things_balloon as BA
import kit_street_parts as P
import kit_street_walls as W
import surf as S
from kit_kapadokya_things_balloon import CREAM, DEEP, GOLD, N, NAVY, ORANGE, RED, Shape, _pick, _tri, cloth_, leather, steel
from kit_street_race import over
from noise import cells, fbm, rand, step
from shape import B
from surf import C, Mat, mix, sat, sc


# ==================================================================================================== the stage
def deckwood(name='deckwood', color='#b98a58', w=.20):
    """Planks across the stage: uv u metres along the plank, v 0..w across it; joints, nails, grey weather, a few new boards."""
    base = P.timber(name + '0', color, .45, 5, rough=.8); f0 = base.f; bc = C(color)
    def f(q):
        r = f0(q); c = r['c']; v = q.uv[:, 1] % 1.0; e = np.minimum(v, w - v); j = step(e, .009, .003); new = q.rnd > .90; c = np.where(new[:, None], c * np.array((1.22, 1.12, .95), np.float32), c); n = q.fbm(1.1, 4, .6, 3); c = sc(c, .86 + .26 * n); c = mix(c, C('#2a1e15') * .7, j * .92); d = np.minimum(np.abs(np.abs(q.y) - 1.36), np.abs(q.y)); k = np.abs(np.abs(v - w / 2) - w * .27); nail = step(np.hypot(d, k), .0085, .0055); c = mix(c, C('#4a3a30') * .6, nail * .9); run = step(np.hypot(d * .6, k * 2.4), .05, .0) * .22; c = sc(c, 1 - run); r['c'] = c; r['h'] = r['h'] - .006 * j - .001 * nail; r['paint'] = 0.0; return r
    m = Mat(name, f, avg=bc * .8, rough=.8, spec=.22); return m


def valance(name, L):
    """Cut cloth along the edge of the stage: scallops in red, gold and cream (uv: u metres along, v 0 top … 1 bottom)."""
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; k = np.floor(u / .50).astype(int); fr = (u / .50) % 1 - .5; c = _pick((RED, CREAM, GOLD, CREAM), k % 4); e = 1 - np.abs(v - (.62 + .36 * np.sqrt(np.clip(1 - (fr * 2) ** 2, 0, 1)))) / .055; c = mix(c, C(DEEP), np.clip(e, 0, 1) > .3); st = step(np.abs(v - .16), .035, .025); c = mix(c, C(NAVY), st); n = q.fbm(4, 4, .6, 2); c = sc(c, .82 + .3 * n); L_ = P.Now.look.dir.astype(np.float32); bk = np.clip(-(q.N @ L_), 0, 1); em = sat(c, 1.25) * P.Now.look.sun * (.20 * bk / math.pi)[:, None]
        return dict(c=c, h=.02 * np.sin(u * 2 * math.pi / .5) * v, rough=.9, emit=em)
    return Mat(name, f, avg=C(RED) * .7, rough=.9, spec=.08)


def bentwood(name='bentwood', color='#a8713c'):
    """Glued layers of ash bent over a form: uv u metres along, v around; dark lines between the layers, clear lacquer."""
    b0 = C(color)
    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; k = v * 16; g = fbm(np.column_stack([u * .8, k * 3.0, 0 * u]).astype(np.float32), 1, 4, .62, 4); r = rand(np.floor(k).astype(int), seed=5); c = sc(mix(b0 * .62, b0 * 1.25, step(g, .25, .75)), .84 + .32 * r); ln = step(np.abs(k - np.round(k)), .10, .03); c = sc(c, 1 - .45 * ln); c = sc(c, 1 - .4 * step(q.ao, .1, .8)); c = mix(c, c * 1.35, q.edge * .5); return dict(c=c, h=-.001 * ln, rough=np.full(q.n, .42, np.float32))
    return Mat(name, f, avg=b0 * .85, rough=.42, spec=.35)


def bulb():
    """Small lamps that burn since the night: warm glass, brighter in the middle."""
    def f(q): k = np.clip(np.abs(q.N[:, 1]) * .5 + .5, 0, 1); return dict(c=np.full((q.n, 3), .10, np.float32), h=np.zeros(q.n, np.float32), rough=.2, emit=np.array((1.55, .74, .13), np.float32) * (.55 + .55 * k)[:, None])
    m = Mat('bulbs', f, avg='#ffd08a', rough=.2, spec=.6); m.dens = 1.6; return m


def rib(x, y0=-1.56, top=6.7):
    """Curve of a rib in the plane x: up on the far side, outwards, and over the middle of the deck."""
    return P.spline([(x, y0, -.34), (x, y0 - .02, .30), (x, y0 - .42, 1.7), (x, y0 - .78, 3.3), (x, y0 - .62, 4.8), (x, y0 + .10, 6.0), (x, y0 + .95, 6.58), (x, y0 + 1.56, top)], 3)


def stage():
    b = B('balloon_stage_10', 21); L, w = 10.0, 1.5; dw = over(deckwood(), 'deckwood_painted', W.arrows((1.25, 2.15, 3.05), BA.CREAM, .50, .62, .135, L, rub=.30)); dw.dens = 1.5; tb = P.timber('stagebeam', '#8c6238', .4, 7); ir = P.plain('forged', '#33302e', .5, .5, vary=.15, scale=8, edge=.6); bw = bentwood(); br = BA.brass(); rp = P.plain('hemp', '#cbb48a', .92, .1, vary=.22, scale=26, edge=.2)
    # deck: one board after the other, none exactly like the next
    n = 50; r = np.random.default_rng(4)
    for i in range(n):
        x0, x1 = L * i / n, L * (i + 1) / n; a, c = w + .012 * r.random(), w + .012 * r.random(); z = -.004 * r.random(); rn = r.random(); o = float(int(r.random() * 40)); uv = lambda x, y: (y + 2 + o, (x - x0)); q = ((x0, -a, z), (x1, -a, z), (x1, c, z), (x0, c, z)); b.face(q, dw, [uv(p[0], p[1]) for p in q], rn)
        for s, e in ((-1, a), (1, c)): p, u = ((x0, s * e), (x1, s * e)) if s < 0 else ((x1, s * e), (x0, s * e)); b.face(((*p, -.05), (*u, -.05), (*u, z), (*p, z)), tb, ((0, 0), (.2, 0), (.2, .05), (0, .05)), rn)
    un = P.plain('stageunder', '#4a3524', .9); un.dens = .22; b.quad((0, w, -.055), (L, w, -.055), (L, -w, -.055), (0, -w, -.055), un); b.quad((0, -w, -.046), (L, -w, -.046), (L, w, -.046), (0, w, -.046), un)        # the second one closes the joints between the boards: no bright lines that flicker on a small screen
    # beams below: two long ones, the end beams stick out and are bound with iron
    for y in (-1.34, 1.34): P.beam(b, (-.22, y, -.17), (L + .22, y, -.17), .15, .23, tb, r=.012)
    for x in (.02, 2.5, 5.0, 7.5, L - .02): P.beam(b, (x, -1.72, -.355), (x, 1.66, -.355), .16, .15, tb, r=.012)
    for x in (-.075, L + .005): P.beam(b, (x + .035, -1.50, -.10), (x + .035, 1.50, -.10), .07, .20, tb, r=.008)
    # cloth along the edge to the lane and round the front
    va = valance('stagevalance', L); m = 20; dz = .46
    f = lambda u: (u, 1.555 + .02 * math.sin(u * 2 * math.pi / .5), -.075)
    arc = [(a + .5, min(1.0, .665 + .36 * math.sqrt(max(0.0, 1 - 4 * a * a)))) for a in (-.5, -.475, -.38, -.20, 0, .20, .38, .475, .5)]        # the lower edge of a lap, just outside its dark seam
    def lap(p, q, u0, u1, lean, sid): p, q, e = np.array(p), np.array(q), np.array(lean); b.face([tuple(p + (q - p) * t + e * v + (0, 0, -dz * v)) for t, v in arc] + [tuple(q), tuple(p)], va, [(u0 + (u1 - u0) * t, v) for t, v in arc] + [(u1, 0), (u0, 0)], .5, False, sid)
    for i in range(m): lap(f(L * (i + 1) / m), f(L * i / m), L * (i + 1) / m, L * i / m, (0, .03, 0), 9)
    for i in range(6): lap((-.17, w - .5 * i, -.075), (-.17, w - .5 * (i + 1), -.075), .5 * i, .5 * (i + 1), (-.02, 0, 0), 11)
    # ribs
    xs = (.32, 5.0, 9.68); tips = []
    for x in xs:
        c = rib(x); P.sweep(b, c, [(-.055, -.075), (.055, -.075), (.055, .075), (-.055, .075)], bw, up=(1, 0, 0)); tips.append(c[-1]); P.beam(b, (x, -1.56, -.36), (x, -1.56, .16), .14, .20, ir, r=.01)
        for j in (6, 12, 17): t = c[j + 1] - c[j - 1]; t = t / np.linalg.norm(t); b.tube([c[j] - t * .035, c[j] + t * .035], .105, br, 6)
        b.tube([c[-1] + (0, .0, .13), c[-1] + (0, .09, .06), c[-1] + (0, .09, -.02), c[-1] + (0, 0, -.09), c[-1] + (0, -.09, -.02), c[-1] + (0, -.09, .06)], .018, ir, 4, closed=True)
    # low rope rail on the far side
    for x in (2.5, 7.5): b.tube([(x, -1.53, -.05), (x, -1.56, .92)], [.032, .026], bw, 6, True)
    for z in (.88, .46):
        p = [xs[0], 2.5, 5.0, 7.5, xs[2]]; yy = lambda x, z: -1.56 - (.0 if x in (2.5, 7.5) else .13 * z)
        for u, v in zip(p[:-1], p[1:]): b.tube(P.rope((u, yy(u, z) + .05, z), (v, yy(v, z) + .05, z), .07, 5), .017, rp, 4)
    # two kilims over the rope, seen from the lane; bags of sand on the corners
    import kit_kapadokya_things_props as PR
    for x, w_, sd, fr in ((1.02, .92, 0, .60), (5.92, 1.06, 4, .64)):
        with b.at(x=x + w_, y=-1.62, rot=180): PR.drape(b, 0, w_, 0, .86, sd, fr, .40, .03, 4, .014, False, wind=.03)
    sk = P.plain('sandbag', '#b89c6e', .95, .1, vary=.35, scale=11, edge=.4)
    for x, y, a in ((-.24, 1.30, 0), (-.24, -1.28, 1), (-.26, .98, 2), (3.4, 1.76, 3), (8.9, 1.76, 4)): zb = -.62 - .05 * (a % 3); b.tube([(.0, y, -.045) if x < 0 else (x, 1.48, -.045), (x, y, -.045), (x, y, -.15)], .015, ir, 4, caps=True); b.tube([(x, y, -.10), (x, y, zb + .16)], .012, rp, 3); P.turn_at(b, (x, y, zb), sk) if hasattr(P, 'turn_at') else b.lathe([(0, -.22), (.10, -.20), (.125, -.08), (.10, .06), (.035, .13), (.055, .17), (0, .18)], sk, 7, x, y, zb)
    # balloon with frame, burner and ropes
    zf = 7.55; cx = L / 2; sh = Shape(9.0, 8.95, rows=15, crown=.78)
    with b.at(x=cx): BA.burner(b, zf, 1.5, 1.1, True, 1, 7); BA.wires(b, zf, sh.z0 + .02, float(sh.r(0)), 1.5, 1.1, 12)
    BA.envelope(b, 's', sh, .55, cx=cx, name='env_s', drop=.60, deep=.62, cone=.42)
    for i, t in enumerate(tips):
        for s in (-1, 1): e = (cx + (.75 if i > 1 else -.75 if i < 1 else .30 * s), s * .55, zf); b.tube([t + (0, .02 * s, .10), e], .020, rp, 4)
    # lamps between the ribs, pennants
    k = [6, 13]; bl = bulb(); wr = P.plain('cable', '#26282a', .6, vary=.05); col = (RED, GOLD, CREAM, NAVY)
    for u, v in zip(xs[:-1], xs[1:]):
        a, c = rib(u)[16], rib(v)[16]; q = P.rope(a + (0, .12, -.1), c + (0, .12, -.1), .55, 8); b.tube(q, .008, wr, 3)
        for i, p in enumerate(q[1:-1]): P.turn_at(b, p, bl) if hasattr(P, 'turn_at') else b.lathe([(0, -.13), (.042, -.085), (.030, -.03), (.014, 0)], bl, 5, p[0], p[1], p[2])
        a, c = rib(u)[9], rib(v)[9]; q = P.rope(a + (0, .1, 0), c + (0, .1, 0), .30, 10); b.tube(q, .006, wr, 3)
        for i, (p, s) in enumerate(zip(q[:-1], q[1:])):
            m_ = (p + s) / 2; d = (s - p) * .40; ct = cloth_(col[i % 4])
            with b.moving(wind=.25): b.face((m_ - d, m_ + d, m_ + (0, .026, -.34)), ct); b.face((m_ + d, m_ - d, m_ + (0, .020, -.34)), ct)
    b.extras = dict(kind='roof', top=[[0.0, 0.0], [L, 0.0]], surf='wood', half=1.45, body=.5); return b


# ==================================================================================================== the balloon that is being filled
def pat_e(g, u, t):
    """Rings of sunrise colours, seen from the mouth like the inside of a shell; every third gore a golden ray."""
    x = g + (u + 1) / 2; zz = _tri(x / 2); k = (t + .030 * zz) / .115; i = np.floor(k).astype(int) % 6; i = np.array([0, 2, 3, 4, 3, 5])[i]; a = np.abs(u); ray = (g % 3 == 0) & (a < .55 * np.clip(1 - np.abs(t - .52) / .42, 0, 1)); i = np.where(ray, np.where(a < .26 * np.clip(1 - np.abs(t - .52) / .42, 0, 1), 4, 3), i); i = np.where(t < .05, 5, i); i = np.where(t > .93, 5, i); return _pick((RED, DEEP, ORANGE, GOLD, CREAM, NAVY), i)


BA.PATTERN['e'] = pat_e; BA.TRIM['e'] = (NAVY, GOLD, RED)


def cloth_lying(name, pat, L_, inner=False, glow=.0):
    """Cloth of the half filled envelope. uv: u 0..1 across a gore, v = t; soft folds that run from the mouth; the inside is lit by the sun on the other side."""
    f0 = BA.PATTERN[pat]
    def f(q):
        L = P.Now.look.dir.astype(np.float32); sun = P.Now.look.sun; g = np.clip((q.rnd * N).astype(int), 0, N - 1); u = np.clip(q.uv[:, 0] * 2 - 1, -1, 1); t = np.clip(q.uv[:, 1], 0, 1); a = np.abs(u); c = f0(g, u, t); k = np.floor(t * 23 + .35).astype(int); c = sc(c, .92 + .16 * rand(g, k, seed=7)); s = t * L_; n1 = q.fbm((.8, .8, .8), 3, .6, 3); n2 = q.fbm(2.6, 3, .6, 4)
        fo = .030 * np.sin(u * 6.3 + 6 * n1 + g) * (.35 + np.exp(-s / 3.0) * 1.2) + .035 * np.sin(s * 3.1 + 9 * n1 + 2.0 * g) * (1 - a * .5) + .05 * (n2 - .5) + .10 * (n1 - .5); hw = .5; m = (1 - a) * hw; tape = step(m, .032, .020); kk = t * 23 + .35; seam = step(np.abs(kk - np.round(kk)) * L_ / 23, .022, .010)
        c1 = sc(c, 1 - .18 * seam); c1 = mix(c1, c * .45 + C('#3a332c') * .25, tape * .85); c1 = sc(c1, .90 + .20 * n2); nl = (q.N * L).sum(1)
        if inner: E = np.clip(-nl, 0, 1) * 1.15 + .16; h = fo * .8              # q.N looks inwards here: the sun stands behind the cloth where −N·L > 0
        else: E = np.clip(-nl, 0, 1) * .22 + .085 + .07 * np.exp(-((t - .35) / .3) ** 2); h = -.22 * (u * u) * .5 + fo
        ct = BA.through(c1); em = ct * sun * (E * .95 / math.pi * (1 - .7 * tape - .3 * seam))[:, None]; top = em.max(1, keepdims=True); em = em / np.sqrt(1 + (top / 1.9) ** 2)
        if glow: em = em + ct * np.array((1.0, .62, .26), np.float32) * (glow * np.exp(-s / 5.5) * (1.0 if inner else .55))[:, None]
        return dict(c=c1 * (.45 if inner else 1.0), h=h, rough=.75, emit=em)
    m = Mat(name, f, avg=C(ORANGE) * .6, rough=.75, spec=.12); m.strip = True; return m


def lying(x0=-7.4, k=.60, rows=12, inside=6):
    """Points of the half filled envelope: at(g, u, t) with the axis along +x and the mouth at x0."""
    sh = Shape(8.7, 0, rows=rows, bulge=.12, tall=1.02, crown=.9); lift = lambda t: 1.0
    def at(g, u, t, inn=0.0):
        a = (g + .5 + u / 2) * 2 * math.pi / N - math.pi / 2; r = float(sh.r(t)) * k; hw = r * math.pi / N; X = x0 + float(sh.z(t)) * 1.02; s = t * sh.L; mo = math.exp(-s / 2.2); y = r * (1.12 + .10 * mo) * math.cos(a); zc = r * .66 + mo * .42; dent = -.34 * math.exp(-((math.sin(a) - 1) / .22) ** 2) * math.exp(-((t - .50) / .13) ** 2) - .22 * math.exp(-((a - 2.3) / .30) ** 2) * math.exp(-((t - .70) / .12) ** 2) - .25 * math.exp(-((a - .8) / .30) ** 2) * math.exp(-((t - .30) / .10) ** 2)
        d = .16 * hw * 2 * (1 - u * u) + dent + .10 * r / 5 * math.sin(3 * a + 5 * t) + .05 * math.sin(5 * a + 11 * t) * min(1, r / 3) + .07 * math.sin(9 * t + g * 2.4) * min(1, r / 3) * (1 - u * u) - inn; y += d * math.cos(a); z = zc + r * .80 * math.sin(a) + d * math.sin(a); return (X + .10 * math.sin(a * 5) * (t < .02), y, max(z, .035 + .02 * math.sin(a * 7) ** 2 + (.03 if inn else 0)))
    return sh, at


def balloon_lying():
    b = B('balloon_lying', 22); sh, at = lying(); T = sh.T; ou, inn = cloth_lying('env_e', 'e', sh.L, glow=.35), cloth_lying('env_e_in', 'e', sh.L, True, glow=.9)
    for g in range(N):
        sid = b._sid()
        for j in range(len(T) - 1):
            for e in (0, 1):
                u0, u1 = e - 1, e; q = ((u0 / 2 + .5, T[j]), (u1 / 2 + .5, T[j]), (u1 / 2 + .5, T[j + 1]), (u0 / 2 + .5, T[j + 1])); p = [at(g, u, t) for u, t in ((u0, T[j]), (u1, T[j]), (u1, T[j + 1]), (u0, T[j + 1]))]; b.face(p, ou, q, (g + .5) / N, False, sid)
            p = [at(g, u, t, .05) for u, t in ((-1, T[j]), (1, T[j]), (1, T[j + 1]), (-1, T[j + 1]))]; b.face(p[::-1], inn, ((0, T[j]), (1, T[j]), (1, T[j + 1]), (0, T[j + 1]))[::-1], (g + .5) / N, False, sid + 1)
        b._sid()
    # the crown: the ring in which all tapes end, the vent behind it, the rope that a helper would hold
    cr = [np.array(at(g, -1, T[-1])) for g in range(N)]; cm = np.mean(cr, 0); al = P.shine('alu', '#b9bfc3', .28, 5.0, .3); sid = b._sid()
    for g in range(N): b.face((cr[g], cr[(g + 1) % N], cm + (cr[(g + 1) % N] - cm) * .35 + (.22, 0, 0), cm + (cr[g] - cm) * .35 + (.22, 0, 0)), ou, (((0, .97), (1, .97), (1, .99), (0, .99))), (g + .5) / N, False, sid)
    b.face([cm + (q - cm) * .35 + (.22, 0, 0) for q in cr], al); b.tube([cm + (q - cm) * .36 + (.23, 0, 0) for q in cr[::2]], .035, al, 4, closed=True)
    zt = at(0, 0, T[-1]); b.tube([(zt[0] + .1, 0, .5), (zt[0] + .8, -.2, .06), (zt[0] + 1.6, -.6, .05), (zt[0] + 2.4, -.3, .05)], .02, P.plain('hemp', '#cbb48a', .92, .1, vary=.22, scale=26, edge=.2), 4)
    # basket on its side, burner towards the mouth
    with b.at(x=-10.6, y=0, z=.74, ry=90): BA.basket(b, 2.0, 1.42, 1.12, posts=2.25, cyl=True, cover=(NAVY, GOLD)); BA.burner(b, 2.28, lit=True, seed=0, n=7)
    z0 = .74; ring = [at(g, -1, 0) for g in range(N)]
    for i in range(12): g = i * 2 + 1; p = ring[g]; a = (g / N) * 2 * math.pi - math.pi / 2; b.tube([(-10.6 + 2.28, .40 * math.copysign(1, math.cos(a)), z0 + .52 * math.copysign(1, math.sin(a) + .01)), p], .012, P.plain('wire', '#3a3c40', .5, .4, vary=.05), 3)
    # the crew: two hold the mouth open, one steers the fan
    import kit_kapadokya_things_folk as FO
    fan(b, -9.35, -1.95, 188)
    for who, g, rot, kw in (('hold_a', 21, 150, dict(coat='#b8322a', hat='#d9a02f', hat2='#efe6cf', legs='#3a4d6b')), ('hold_b', 3, 28, dict(coat='#2c5f8a', hat='#c8452e', hat2='#efe6cf', legs='#4a4438', skin='#b98560'))):
        p = ring[g % N]; a = math.radians(rot); FO.folk(b, who, p[0] - .42 * math.sin(a) - .04, p[1] + .42 * math.cos(a), 0, rot, 560, None, 1.5, 1.0, **kw)
    FO.folk(b, 'fan', -9.35 - 1.32, -1.95 - .20, 0, 98, 560, None, 1.5, 1.0, coat='#d9a02f', legs='#2f3a4c', hair='#3a2418'); b.extras = dict(kind='prop'); return b


def fan(b, x, y, rot=0):
    """Petrol fan on wheels: round cage, wooden blades, engine, handles; blows along +x."""
    red, ir, st = P.plain('fanred', '#b3261f', .4, .5, .4, vary=.08), BA.iron(), steel(); wd = P.timber('blade', '#b98a55', .1, 4, rough=.4)
    with b.at(x=x, y=y, rot=rot):
        ring = lambda X, r, n=14: [(X, r * math.cos(a), .82 + r * math.sin(a)) for a in np.arange(n) * 2 * math.pi / n]
        rr = [ring(-.13, .66), ring(-.16, .70), ring(.13, .68), ring(.13, .64), ring(-.13, .63)]; P.skin(b, rr, red, True)
        for r in (.62, .42, .22): b.tube(ring(-.15, r, 12), .008, st, 3, closed=True)
        for a in np.arange(6) * math.pi / 6: b.tube([(-.155, .66 * math.cos(a), .82 + .66 * math.sin(a)), (-.155, -.66 * math.cos(a), .82 - .66 * math.sin(a))], .007, st, 3)
        for a in (.5, .5 + math.pi / 2, .5 + math.pi, .5 + 1.5 * math.pi):
            c, s = math.cos(a), math.sin(a); f = lambda u, v: (.05 * (u - .5) * 2 * (1 - .4 * v), (.08 + .52 * v) * c - (u - .5) * .15 * s, .82 + (.08 + .52 * v) * s + (u - .5) * .15 * c); P.cloth2(b, f, 1, 2, wd, t=.012)
        P.rbox(b, .16, .56, -.17, .17, .62, .98, ir, .03); P.rbox(b, .22, .50, -.14, .14, .98, 1.10, red, .03); b.tube([(-.05, .0, .82), (.2, 0, .82)], .05, st, 6)
        for s in (-1, 1): b.tube([(-.05, s * .60, .52), (.10, s * .56, .16), (.75, s * .30, .16), (.95, s * .30, .95)], .02, red, 5); P.turn_y(b, .10, s * .66, .17) if hasattr(P, 'turn_y') else None
        ru = P.plain('fanrubber', '#232325', .85, .1)
        for s in (-1, 1):
            with b.at(x=.10, y=s * .66, z=.17, rx=90): P.turn(b, [(.09, -.045), (.17, -.045), (.17, .045), (.09, .045), (0, .03)], ru, 10); P.turn(b, [(.0, -.05), (.09, -.045)][::-1], st, 8)


def balloon_basket():
    """Basket that waits on the grass, burner mounted, a coil of rope and two bottles beside it."""
    b = B('balloon_basket', 23); BA.basket(b, 2.0, 1.42, 1.12, rim=6, cover=(RED, GOLD)); BA.burner(b, 2.28, n=10); rp = P.plain('hemp', '#cbb48a', .92, .1, vary=.22, scale=26, edge=.2)
    for i in range(3): b.tube([((.27 - .02 * i) * math.cos(a) - 1.45, (.27 - .02 * i) * math.sin(a) - .35, .03 + .045 * i) for a in np.arange(12) * math.pi / 6], .025, rp, 4, closed=True)
    st = steel()
    for x, y in ((1.32, .28), (1.40, -.10)):
        with b.at(x=x, y=y): P.turn(b, [(.15, 0), (.155, .06), (.155, .78), (.12, .88), (.05, .92), (.05, .99), (0, 1.0)], st, 10); P.turn(b, [(.158, .30), (.158, .38)], P.plain('fanred', '#b3261f', .4, .5, .4, vary=.08), 10)
    b.extras = dict(kind='prop'); return b


MODELS = dict(balloon_stage_10=stage, balloon_lying=balloon_lying, balloon_basket=balloon_basket)
