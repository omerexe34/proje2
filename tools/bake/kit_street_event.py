"""Race dressing of the street, second generation: wooden kickers, gates, finish arch, barriers, signs, tyre wall, straw bales, feet of the poles. Names, sizes, riding lines and extras are those of
kit_street_race.py (which still builds the garage and the things that nobody uses); kit_street.py takes these instead."""
import math

import numpy as np
from PIL import ImageColor, ImageDraw

import kit_street_green as G
import kit_street_parts as P
import kit_street_race as R
import surf as S
from kit_street_parts import C, Mat, beam, canvas, glyph, mix, rand, rbox, sc, skin, spline, step, turn, write
from kit_street_race import CREAM, DEEP, FAR, GREY, INK, NEAR, RED, across, at, kick, poster, rimboard, title, top, truss
from noise import cells, fbm
from shape import B

TAU = 2 * math.pi
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v) + 1e-12)


# ---------------------------------------------------------------------------------------------------- materials
def dens(m, k, along=1.0): m.dens = k; m.less_along = along; return m           # more pixels per metre for what passes close to the camera; along: share of them along a long piece (grain)


def decking(name, line, arrows=(), seed=1, lip=0.52, age=0.42):
    """Boards of a riding surface, sawn from several logs: growth rings that bend around knots, cracks at the ends, two screws with a run of rust over every joist; striped lip, edge lines and
    arrows whose paint comes off along the grain; the tracks are those of a knobbly tyre."""
    xl = line[-1][0]; pal = np.array([C(x) for x in ('#c4925a', '#b38049', '#a0703f', '#bb9d76', '#97836a', '#d0a670', '#a98456', '#8c7862')])

    def f(q):
        i = (q.rnd * 99991).astype(int); r1, r2, r3 = (rand(i, seed=seed * 7 + k) for k in (1, 2, 3)); o = (q.rnd * 7919) % 40; u, v = q.uv[:, 0], q.uv[:, 1]; a = v - o * 0.37 - 1.0; L = lambda su, sv, k, oc=4, g=0.6, **kw: fbm(np.column_stack([u * su, v * sv, q.rnd * 61]).astype(np.float32), 1, oc, g, seed * 13 + k, **kw); up = step(q.NG[:, 2], 0.5, 0.8)
        base = sc(pal[np.minimum((r1 * len(pal)).astype(int), len(pal) - 1)], 0.84 + 0.30 * r2); f1, _, kr, _ = cells(np.column_stack([u + q.rnd * 190, v * 2.2]).astype(np.float32), 0.62, 0.9, seed + 5); has = kr > 0.42; near = step(f1, 0.17, 0.0) * has
        ph = v * (30 + 26 * r3) + 3.4 * (L(0.55, 2.4, 1, 3) - 0.5) + 2.8 * near + r1 * 9; ring = (0.5 + 0.5 * np.sin(ph * TAU)) ** 1.5; fine = L(5, 260, 2, 2, 0.5); c = sc(base, (0.74 + 0.38 * ring) * (0.86 + 0.28 * fine)); c = mix(c, c * np.array([1.0, 0.86, 0.70], np.float32), near * 0.6); knot = step(f1, 0.024, 0.011) * has; c = mix(c, C('#4b2f18'), knot * 0.85); c = mix(c, C('#2e1d10'), step(np.abs(f1 - 0.024), 0.006, 0.002) * has * 0.6)
        big = q.fbm(1.25, 4, 0.6, seed + 3); grey = step(0.62 * big + 0.38 * r2, 0.38, 0.70) * age; c = mix(c, (c.mean(1, keepdims=True) * np.array([1.05, 1.0, 0.93], np.float32)), grey); end = step(np.abs(q.y), 1.02, 1.19); crack = step(L(1.6, 95, 7, 3, 0.6, ridged=True), 0.80, 0.93) * (0.22 + 0.78 * end); c = mix(c, C('#2b1c10'), crack * 0.8); c = sc(c, 1 - 0.20 * end)
        wd = 0.142; dy = np.min([np.abs(q.y - y) for y in (-1.115, 0.0, 1.115)], 0); da = np.minimum(np.abs(a - 0.032), np.abs(a - wd + 0.034)); d = np.hypot(dy, da); run = np.exp(-dy / 0.030) * step(da, 0.007, 0.002) * step(dy, 0.10, 0.02); c = mix(c, C('#5b3a22'), (run * 0.55 + step(d, 0.017, 0.006) * 0.45) * up)
        n = 0.42 * L(3.2, 52, 11) + 0.33 * q.fbm(13, 4, 0.6, 7) + 0.25 * L(12, 260, 12, 2) + q.edge * 0.13 + 0.05 * step(np.abs(q.y), 0.45, 0.10); h = 0.0007 * ring + 0.0004 * fine - 0.0022 * crack - 0.0012 * knot; ro = np.full(q.n, 0.74, np.float32); X = q.x - (xl - lip); jobs = [(step(np.abs(np.abs(q.y) - 1.10), 0.058, 0.055), CREAM, 0.46)]
        for x in arrows:
            w = q.x - x + np.abs(q.y) * 0.62; jobs += [(step(np.abs(w), 0.122, 0.119) * step(np.abs(q.y), 0.70, 0.697), CREAM, 0.50), (step(np.abs(w + 0.185), 0.026, 0.023) * step(np.abs(q.y), 0.70, 0.697), RED, 0.50)]
        if lip: jobs += [(step(X, 0, 0.003), RED, 0.30), (step(X, 0, 0.003) * (np.floor((q.y + 5 + (X - lip / 2) * 0.8) / 0.24) % 2 > 0), CREAM, 0.33), (step(np.abs(X + 0.022), 0.016, 0.013), INK, 0.35)]
        for k, col, wear in jobs: t0 = 0.80 - 0.34 * wear; on = np.asarray(k, np.float32) * up * (1 - step(n, t0, t0 + 0.035)); pc = sc(np.broadcast_to(C(col), (q.n, 3)), (0.88 + 0.18 * big) * (0.93 + 0.12 * ring) * (0.95 + 0.10 * r2)); c = mix(c, pc, on * 0.97); ro = ro * (1 - on) + 0.50 * on; h = h + 0.0005 * on
        c = mix(c, C('#8f9397'), step(d, 0.0068, 0.0052) * up); c = mix(c, C('#1b1c1e'), step(np.hypot(dy, da * 1.0), 0.0026, 0.0014) * up); h = h - 0.0010 * step(d, 0.0085, 0.0065) * up; tr = np.zeros(q.n, np.float32)
        for j, (y0, turn_, dark) in enumerate(((-0.30, 0.030, 0.42), (-0.10, -0.014, 0.62), (0.06, 0.010, 0.66), (0.17, -0.022, 0.50), (0.40, -0.034, 0.36))):
            e = q.y - y0 - turn_ * q.x - 0.012 * np.sin(q.x * (1.3 + 0.3 * j) + j); ae = np.abs(e); ph_ = (q.x / 0.058 + 0.37 * j) % 1; mid = step(np.abs(ae - 0.007), 0.0055, 0.0035) * step(np.abs(ph_ - 0.28), 0.20, 0.16); sd = step(np.abs(ae - 0.024), 0.0065, 0.0045) * step(np.abs(ph_ - 0.72), 0.24, 0.20); tr = np.maximum(tr, dark * np.maximum(np.maximum(mid, sd), 0.42 * step(ae, 0.032, 0.020)) * step(q.fbm((0.8, 5, 5), 3, 0.6, 41 + j), 0.30, 0.58))
        c = mix(c, C('#242120'), tr * up * step(q.x, 0.0, 0.35)); mud = step(q.fbm(2.3, 5, 0.62, 21) + 0.30 * step(q.x, 1.0, 0.0) + 0.14 * step(np.abs(q.y), 0.6, 0.1), 0.62, 0.92) * 0.50 * up; c = mix(c, sc(np.broadcast_to(C('#8a765c'), (q.n, 3)), 0.8 + 0.4 * fine), mud); gap = step(np.minimum(a, wd - a), 0.007, 0.0) * up; c = sc(c, (1 - 0.35 * gap) * (1 - 0.40 * step(q.ao, 0.2, 0.95)))
        return dict(c=c, h=h, paint=0.0, rough=ro + 0.2 * mud)
    return dens(Mat(name, f, avg='#a37b4c', rough=0.74, spec=0.3), 2.3)


def treadplate(name='kick_plate'):
    """Chequer plate of steel: small raised lenses, crossed in turn, polished on top, dirt and a little rust between them."""
    def f(q):
        s = 0.036; a, b_ = q.x / s, q.y / s; i, j = np.floor(a), np.floor(b_); o = (i + j) % 2 > 0; x, y = (a - i - 0.5) * s, (b_ - j - 0.5) * s; X = np.where(o, x + y, x - y) * 0.7071; Y = np.where(o, y - x, x + y) * 0.7071; ln = step(np.hypot(X / 0.0155, Y / 0.0050), 1.05, 0.70); n = q.fbm(7, 4, 0.62, 3); fi = q.fbm(80, 2, 0.5, 4); way = step(np.abs(q.y), 0.75, 0.25); c = sc(mix(C('#4a4d4f'), mix(C('#6f7375'), C('#8b8f91'), way), ln), 0.84 + 0.28 * n); ru = step(q.fbm(16, 5, 0.64, 5) + 0.16 * step(np.abs(q.y), 0.95, 1.16), 0.66, 0.80) * (1 - 0.6 * ln); c = mix(c, C('#5e4330'), ru * 0.45); dirt = step(q.fbm(3, 4, 0.6, 6), 0.34, 0.66) * (1 - 0.8 * ln) * 0.55; c = mix(c, C('#6b5f4e'), dirt)
        d = np.hypot(np.abs(q.x + 0.18), (np.abs(q.y) % 0.387) - 0.19); c = mix(c, C('#3a3d40'), step(d, 0.012, 0.009)); c = mix(c, C('#b9bdbf'), step(d, 0.008, 0.006)); return dict(c=sc(c, 0.95 + 0.1 * fi), h=0.0016 * ln - 0.001 * step(d, 0.012, 0.009), paint=0.0, rough=0.62 + 0.25 * np.maximum(ru, dirt))
    return dens(Mat(name, f, avg='#55585a', rough=0.62, spec=0.30), 1.5)


def eyelets(w, h, nx, ny=0, inset=0.034):
    """Places (metres) of the metal rings around the edge of a banner: nx along the upper and lower edge, ny more on every side."""
    X = np.linspace(inset, w - inset, nx); out = [(x, y) for y in (inset, h - inset) for x in X]; return out + [(x, y) for x in (inset, w - inset) for y in np.linspace(inset, h - inset, ny + 2)[1:-1]]


def tarpaulin(name, im, w, h, holes, age=0.16, fold=1.0, gloss=0.30, k=1.0):
    """Printed lorry tarpaulin, w × h metres (uv 0..1): welded hem with two stitch lines, brass eyelets at `holes`, creases that run out of them, wide folds, a dull shine, some street dust."""
    pic = P.art(im); H = np.array(holes, float); sd = sum(map(ord, name)) % 89

    def f(q):
        u, v = np.clip(q.uv[:, 0], 0, 1), np.clip(q.uv[:, 1], 0, 1); x, y = u * w, v * h; c = S.sample(pic, u, v, False, 1.0)[:, :3]; n = q.fbm(5, 4, 0.62, sd); hh = 0.0060 * fbm(np.column_stack([x * 1.7, y * 0.75, x * 0 + sd]).astype(np.float32), 1, 3, 0.55, sd) + 0.0016 * fbm(np.column_stack([x * 7, y * 4, x * 0]).astype(np.float32), 1, 2, 0.5, sd + 1); near = np.full(q.n, 9.0, np.float32); cr = np.zeros(q.n, np.float32)
        for i, (hx, hy) in enumerate(H): dx, dy = x - hx, y - hy; d = np.hypot(dx, dy); near = np.minimum(near, d); a = np.arctan2(dy, dx); cr = cr + np.sin(a * 7 + i * 2.4 + 1.1 * np.sin(a * 3)) * np.exp(-(d - 0.015).clip(0) / 0.13) * step(d, 0.012, 0.035)
        hh = (hh + 0.0022 * cr) * fold; e = np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)); st = step(np.abs(e - 0.056), 0.0022, 0.0008) + step(np.abs(e - 0.012), 0.0022, 0.0008); hh = hh + 0.0010 * step(e, 0.058, 0.054); c = sc(c, (0.93 + 0.12 * n) * (1 - 0.16 * np.clip(st, 0, 1)) * (1 + 0.05 * step(e, 0.058, 0.054)))
        if age: wear = step(q.fbm(7, 5, 0.65, sd + 3) + q.edge * 0.10, 0.97 - 0.26 * age, 1.01 - 0.26 * age); c = mix(c, C('#c9c3b6'), wear * 0.5); low = step(v + 0.25 * (n - 0.5), 0.22, 0.0) * age * 1.4; c = mix(c, C('#8f8068'), np.clip(low, 0, 0.45))
        ringm = step(near, 0.0165, 0.0150) * step(near, 0.0075, 0.0090); c = mix(c, C('#c9b98a'), ringm); c = mix(c, C('#0e0f11'), step(near, 0.0090, 0.0075)); hh = hh + 0.0012 * ringm; return dict(c=c, h=hh, paint=0.0, rough=np.where(ringm > 0.5, 0.35, 0.40 + 0.12 * n).astype(np.float32))
    return dens(Mat(name, f, avg=pic[..., :3].reshape(-1, 3).mean(0), rough=0.42, spec=0.45, coat=gloss, soft=0.12), k)


def tarp(b, P0, P1, P2, P3, mat, nx=7, m=2, belly=0.016, scallop=0.012, t=0.006, cell=2, back=None):
    """Banner between four corners (lower left, lower right, upper right, upper left), held at nx points above and below: its edges sag a little between them, the cloth in between is never quite flat."""
    P0, P1, P2, P3 = (np.asarray(p, float) for p in (P0, P1, P2, P3)); n = np.cross(P1 - P0, P3 - P0); n = unit(n); Z = unit(P3 - P0); X = unit(P1 - P0); hh = np.linalg.norm(P3 - P0)

    def f(u, v): p = (P0 * (1 - u) + P1 * u) * (1 - v) + (P3 * (1 - u) + P2 * u) * v; e = abs(math.sin(math.pi * u * (nx - 1))); return p + Z * scallop * e * ((1 - v) ** 5 - v ** 5) + n * belly * (math.sin(math.pi * v) * (0.6 + 0.4 * math.sin(u * 11 + 1.3)) + 0.45 * (e - 0.5) * abs(2 * v - 1)) + X * 0.012 * math.sin(math.pi * v) * ((1 - u) ** 9 - u ** 9) * min(1, hh)
    P.cloth2(b, f, max(1, (nx - 1) * cell), m, mat, back, t); return f


def ties(b, holes, w, h, f, tube, m, r=0.0030):
    """Cable ties from the eyelets around the tube of the frame. f: the function that tarp() gives back; tube(u, v) → the place on the tube next to an eyelet."""
    for x, y in holes:
        u, v = x / w, y / h; p = np.asarray(f(u, v)); q = np.asarray(tube(u, v), float); d = unit(q - p); s = unit(np.cross(d, (0, 0, 1.0)) if abs(d[2]) < 0.9 else np.cross(d, (1.0, 0, 0))); a = np.cross(s, d); L = np.linalg.norm(q - p)
        del s, a; b.tube([p, q + d * min(0.012, 0.3 * L)], r, m, 3)


def sackcloth(name='sacking', color='#b9ab8c', k=2.4):
    """Filled sack of coarse cloth: tight creases that run out of the sewn ends, wide dents where the sand has settled, two thin coloured threads woven in along it, hems with a stitch, dirt below.
    uv as sack() gives it: −1 … 1 from hem to hem (beyond: the hem itself), metres around from the edge on the ground."""
    A = C(color)

    def f(q):
        u, w = q.uv[:, 0], q.uv[:, 1]; a = np.abs(u); d = (1 - a) * 0.285; s = q.rnd * 37 + 5 * (u > 0); L = lambda su, sw, j, oc=3, **kw: fbm(np.column_stack([u * su, w * sw, s]).astype(np.float32), 1, oc, 0.6, 40 + j, **kw); big = q.fbm(2.5, 3, 0.6, 2); n = q.fbm(9, 4, 0.6, 1); fi = q.fbm(70, 2, 0.5, 3); tight = np.exp(-np.clip(d, 0, None) / 0.060) * (a < 1.01)
        cr = L(0.9, 21, 1, 2, ridged=True); fold = step(cr, 0.46, 0.92) * tight; dent = L(2.2, 5.0, 2, 2); soft = step(L(2.6, 9, 3, 2, ridged=True), 0.66, 0.97) * (1 - tight); c = sc(np.broadcast_to(A, (q.n, 3)), (0.80 + 0.36 * big) * (0.88 + 0.24 * fi) * (0.90 + 0.20 * n))
        for w0, col in ((0.225, '#b4502c'), (0.243, '#5d6a63')): c = mix(c, C(col), step(np.abs(w - w0 - 0.004 * (n - 0.5)), 0.0044, 0.0026) * (0.45 + 0.35 * n))
        hem = step(a, 0.985, 1.0); st = step(np.abs(d + 0.013), 0.0030, 0.0014) * (np.abs(((w / 0.013) % 1) - 0.5) < 0.33); c = sc(c, (1 - 0.36 * fold) * (1 - 0.10 * soft) * (1 - 0.10 * hem) * (1 - 0.60 * st)); low = step(w, 0.075, 0.0) + step(w, 0.435, 0.51); dirt = np.clip(step(q.ao, 0.10, 0.80) * 0.62 + low * 0.35 + step(n, 0.56, 0.76) * 0.30, 0, 0.85); c = mix(c, sc(np.broadcast_to(C('#7d6a50'), (q.n, 3)), 0.8 + 0.4 * fi), dirt); return dict(c=c, h=0.011 * dent - 0.0070 * fold - 0.0022 * soft + 0.0025 * hem + 0.0007 * fi, paint=0.0, rough=0.9)
    return dens(Mat(name, f, avg=A * 0.75, rough=0.9, spec=0.10), k)


def sack(b, x, y, z, rot, m, s=1.0, seed=0, over=0.0, nu=6):
    """Filled sand sack as it lies: flat below, plump above, both ends drawn together in a sewn hem whose corners stand out. over: it hangs over something by that height in the middle."""
    r = np.random.default_rng(seed + 11); ph = r.uniform(0, TAU, 6); L, W_, H = 0.285 * s, 0.142 * s, 0.158 * s; sid = b._sid(); U = [-1.0, -0.89, *np.linspace(-0.60, 0.60, nu - 3), 0.89, 1.0]; X = [(-0.70, 0.0), (-1.0, 0.30), (-0.89, 0.72), (-0.44, 0.97), (0.44, 0.97), (0.89, 0.72), (1.0, 0.30), (0.70, 0.0)][::-1]          # half a round of the sack, seen along it

    def pt(u, j):
        e = max(0.0, 1 - abs(u) ** 2.2) ** 0.62; w = W_ * (0.80 + 0.20 * e + 0.10 * max(0, abs(u) - 0.89) / 0.11) * (1 + 0.05 * math.sin(3.1 * u + ph[0])); h = max(0.012 * s, H * e * (1 + 0.08 * math.sin(4.2 * u + ph[1]) + 0.06 * math.sin(9 * u + ph[2]))); y_, z_ = X[j]; side = 1 + (0.30 * (1 - e) if z_ in (0.0,) else 0); lean = 0.10 * W_ * math.sin(2.2 * u + ph[3]) * z_
        return (u * L, w * min(1.0, abs(y_) * side) * math.copysign(1, y_) + lean, h * z_ + over * (1 - u * u) * 0.8 + 0.034 * s * (1 - e) ** 2 * (0.65 + 0.35 * math.sin(ph[4] + (u > 0) * 2)))
    G = [[np.array(pt(u, j)) for j in range(8)] for u in U]; mid = G[len(U) // 2]; ar = np.concatenate([[0], np.cumsum([np.linalg.norm(mid[j + 1] - mid[j]) for j in range(7)])]) / s
    with b.at(x=x, y=y, z=z, rot=rot):
        for i in range(len(U) - 1):
            for j in range(7): b.face((G[i][j], G[i][j + 1], G[i + 1][j + 1], G[i + 1][j]), m, ((U[i], ar[j]), (U[i], ar[j + 1]), (U[i + 1], ar[j + 1]), (U[i + 1], ar[j])), 0.5, False, sid)
            if over: b.face((G[i][7], G[i][0], G[i + 1][0], G[i + 1][7]), m, ((U[i], 0.6), (U[i], 0.8), (U[i + 1], 0.8), (U[i + 1], 0.6)), 0.5)
        for sg, g in ((-1, G[0]), (1, G[-1])):                                  # the hem: two layers of cloth sewn flat on each other
            ya, yb = g[1][1], g[6][1]; z0 = float(np.mean([p[2] for p in g])); y0, y1 = min(ya, yb), max(ya, yb); X0 = sg * L; X1 = sg * (L + 0.030 * s); P = ((X0, y0, z0), (X0, y1, z0), (X1, y1 + 0.004, z0 + 0.010 * s), (X1, y0 - 0.004, z0 + 0.006 * s)); uv = ((sg, 0.12), (sg, 0.38), (sg * 1.105, 0.38), (sg * 1.105, 0.12)); b.face(P if sg < 0 else P[::-1], m, uv if sg < 0 else uv[::-1], 0.5); Q = [(p[0], p[1], p[2] - 0.005) for p in P]; b.face(Q[::-1] if sg < 0 else Q, m, uv[::-1] if sg < 0 else uv, 0.5)


def ballast(name='ballast'):
    """Plate of hot rolled steel under a gate: dark, scratched, bright along its worn edges, rust that creeps in from the border, sand that has run out of the sacks."""
    def f(q):
        n = q.fbm(6, 4, 0.62, 3); fi = q.fbm(60, 3, 0.55, 4); big = q.fbm(1.8, 3, 0.6, 5); c = sc(mix(C('#3f4346'), C('#5b6064'), step(big, 0.3, 0.7)), (0.78 + 0.36 * n) * (0.92 + 0.16 * fi)); ru = step(q.fbm(14, 5, 0.64, 6) + 0.10 * q.edge, 0.60, 0.74); c = mix(c, sc(np.broadcast_to(C('#6b4027'), (q.n, 3)), 0.7 + 0.6 * fi), ru * 0.62); sr = step(fbm(np.column_stack([q.x * 3 + q.y * 9, q.y * 120 - q.x * 40, q.z * 0]).astype(np.float32), 1, 3, 0.6, 8, ridged=True), 0.86, 0.96); c = mix(c, C('#8d9396'), sr * 0.35 * (1 - ru)); c = mix(c, C('#a4a9ac'), step(q.edge, 0.35, 0.95) * 0.55); sand = step(q.fbm(11, 4, 0.6, 9) + 0.42 * step(q.ao, 0.05, 0.75), 0.62, 0.86) * (q.NG[:, 2] > 0.6); c = mix(c, sc(np.broadcast_to(C('#9c8a68'), (q.n, 3)), 0.7 + 0.5 * fi), sand * 0.75); c = sc(c, 1 - 0.55 * step(q.ao, 0.15, 0.95)); return dict(c=c, h=0.0012 * n + 0.001 * sand - 0.0006 * sr, paint=0.0, rough=np.clip(0.62 + 0.2 * np.maximum(ru, sand), 0, 1).astype(np.float32))
    return dens(Mat(name, f, avg='#4a4e50', rough=0.68, spec=0.28), 1.9)


class Yard(R.W):
    """Timbers, metals and sacks that the new pieces share."""
    def __init__(s, seed=0): super().__init__(seed); s.sack = sackcloth(); s.base = ballast(); s.tie = P.plain('cabletie', '#17181a', 0.5, 0.4); s.zinc2 = galva()


def galva(name='galva', color='#a3a8ab', rough=0.38):
    """Hot-dip galvanised steel: large pale crystals, brighter along the edges, some white rust and grease."""
    base = C(color)

    def f(q): _, _, r, _ = cells(q.P, 0.016, 0.95, 5); n = q.fbm(6, 4, 0.6, 2); c = sc(np.broadcast_to(base, (q.n, 3)), (0.80 + 0.22 * r) * (0.84 + 0.30 * n)); k = np.clip(step(q.ao, 0.12, 0.8) * 0.7 + step(n, 0.60, 0.78) * 0.4, 0, 0.8); c = mix(c, C('#6b6253'), k * 0.6); c = mix(c, c * 1.25 + 0.01, q.edge * 0.5); return dict(c=c, h=np.zeros(q.n, np.float32), paint=0.0, rough=np.clip(rough + 0.10 * r + 0.3 * k, 0.1, 0.9))
    return Mat(name, f, avg=base * 0.9, rough=rough, spec=3.2)


# ---------------------------------------------------------------------------------------------------- kickers
GAP = P.plain('deck_gap', '#17120d', 0.95, 0.05)                                # dark between the boards


def boards(b, line, mat, under, hw=1.2, w=0.142, gap=0.0075, th=0.036):
    """Boards across the riding line, their tops exactly on it; every one is cut a little longer or shorter than its neighbour."""
    r = b.r
    for (x0, z0), (x1, z1) in zip(line[:-1], line[1:]):
        L = math.hypot(x1 - x0, z1 - z0); n = max(1, round(L / w)); M4, _ = P.frame((x0, 0, z0), (x1, 0, z1))
        with b.at(m=M4):
            for i in range(n):
                a, e = L * i / n, L * (i + 1) / n; g = gap * (0.7 + 0.6 * r.random()) / 2; ya, yc = -hw - 0.022 + 0.016 * r.random() ** 2, hw + 0.022 - 0.016 * r.random() ** 2; rn = float(r.random()); o = (rn * 7919) % 40; k = 0.0065; P5 = [(a + g, -0.012), (a + g + k, 0.0), (e - g - k, 0.0), (e - g, -0.012)]; us = [0.0, 0.012, L / n - 0.012, L / n]; sid = b._sid()
                for (x0_, z0_), (x1_, z1_), u0, u1 in zip(P5[:-1], P5[1:], us[:-1], us[1:]): b.face([(x0_, ya, z0_), (x1_, ya, z1_), (x1_, yc, z1_), (x0_, yc, z0_)], mat, [(o, u0 + o * .37 + 1.0), (o, u1 + o * .37 + 1.0), (o + yc - ya, u1 + o * .37 + 1.0), (o + yc - ya, u0 + o * .37 + 1.0)], rn, False, 0)
                del sid
            b.face([(0, hw + 0.01, -th), (L, hw + 0.01, -th), (L, -hw - 0.01, -th), (0, -hw - 0.01, -th)], under, [(2 * hw, 0), (2 * hw, L), (0, L), (0, 0)]); b.face([(0, -hw - 0.01, -0.028), (L, -hw - 0.01, -0.028), (L, hw + 0.01, -0.028), (0, hw + 0.01, -0.028)], GAP)          # (deep enough that no lighter shape of the boards ever dips into it)


def kicker(name, h, angle, seed, label):
    b = B(name, seed); wd = Yard(); line = kick(h, angle); XL = line[-1][0]; hw = 1.2; big = h > 0.9; under = P.timber(name + '_under', '#a07a4e', 0.3, seed + 4); boards(b, line, decking(name + '_deck', line, [XL * k for k in ((0.34, 0.58) if not big else (0.27, 0.46, 0.65))], seed), under); paint = P.timber(name + '_rim', '#b08a5c', 0.3, seed, paint=RED, wear=0.42); cream = P.timber(name + '_cream', '#b08a5c', 0.3, seed + 1, paint=CREAM, wear=0.45); a = math.radians(angle); zc = wd.zinc2; tp = treadplate()
    # chequer plate at the foot, bent down at its front edge; steel angle along the lip
    fp = [(-0.275, -0.012), (-0.24, 0.012), (0.02, 0.013), (0.26, at(line, 0.26) + 0.012), (0.50, at(line, 0.50) + 0.007), (0.503, at(line, 0.503) - 0.006)]          # (what lies less than a centimetre above the street flickers with it: the plate goes on over the first boards)
    for (xa, za), (xc, zc_) in zip(fp[:-1], fp[1:]): b.quad((xa, -1.25, za), (xc, -1.25, zc_), (xc, 1.25, zc_), (xa, 1.25, za), tp)
    for sg in (-1, 1): b.face([(x, sg * 1.25, z) for x, z in ([(-0.24, -0.02), (0.50, -0.02)] + fp[1:5][::-1])[::-sg]], tp)
    n_ = np.array([-math.sin(a), 0, math.cos(a)]); t_ = np.array([math.cos(a), 0, math.sin(a)]); e = np.array([XL, 0, h]); b.quad(e + (0, -hw, 0) - n_ * 0.045, e + (0, hw, 0) - n_ * 0.045, e + (0, hw, 0), e + (0, -hw, 0), zc); b.quad(e + (0, hw, 0) - n_ * 0.045 - t_ * 0.002, e + (0, -hw, 0) - n_ * 0.045 - t_ * 0.002, e + (0, -hw, 0) - t_ * 0.002, e + (0, hw, 0) - t_ * 0.002, zc); rbox(b, XL - 0.050, XL - 0.004, -hw + 0.02, hw - 0.02, at(line, XL - 0.03) - 0.155, at(line, XL - 0.03) - 0.050, paint, 0.006, '', 'y'); del t_
    rimboard(b, line, -hw - 0.022, paint, 0.16 if big else 0.14, off=0.004); rimboard(b, line, hw + 0.022, paint, 0.16 if big else 0.14, off=0.004, side=1)
    n = 4 if h < 0.9 else 5 if h < 1.3 else 6; x0 = XL * (0.30 if big else 0.42); xs = [x0 + (XL - 0.07 - x0) * i / (n - 1) for i in range(n)]
    for y, tr in ((-hw + 0.085, True), (0.0, False), (hw - 0.085, True)): truss(b, line, xs, y, wd, wd.frame, 0.075, tr and y < 0, cross=(n - 2,) if y < 0 and not big else ())
    for x in xs[1:]: rbox(b, x - 0.045, x + 0.045, -hw + 0.05, hw - 0.05, at(line, x) - 0.19 - 0.05 * (x == xs[-1]), at(line, x) - 0.055, wd.dark, 0.006, 'fb', 'y')
    beam(b, (XL - 0.03, -hw + 0.12, 0.08), (XL - 0.03, hw - 0.12, at(line, XL) - 0.24), 0.03, 0.09, wd.frame, r=0.004); beam(b, (XL - 0.065, hw - 0.12, 0.08), (XL - 0.065, -hw + 0.12, at(line, XL) - 0.24), 0.03, 0.09, wd.dark, r=0.004)
    xw = XL - 0.118; zw = at(line, xw) - 0.050; m8 = 9; yb = np.linspace(-hw + 0.045, hw - 0.145, m8 + 1)                                                     # boarded wall between the last posts, seen from behind and through the open side
    for i in range(m8):
        x = xw + 0.004 * (i % 2); rn = float(b.r.random()); uv = [(0, 0), (0, yb[i + 1] - yb[i]), (zw, yb[i + 1] - yb[i]), (zw, 0)]; q = [(x, yb[i], -0.02), (x, yb[i + 1], -0.02), (x, yb[i + 1], zw), (x, yb[i], zw)]; b.face(q, cream if i % 2 else paint, uv, rn); b.face([(x_ - 0.018, y_, z_) for x_, y_, z_ in q[::-1]], wd.dark, uv[::-1], rn)
    un = [(XL * 0.16, 0.0), (XL - 0.1, 0.0)] + [(x, max(0.004, at(line, x) - 0.05)) for x in np.linspace(XL - 0.1, XL * 0.16, 10)]; b.face([(x, hw - 0.14, z) for x, z in un], wd.tar); b.face([(x, hw - 0.13, z) for x, z in un[::-1]], wd.dark, un[::-1], 0.5)
    for i in range(14):                                                        # the low wedge is boarded
        xa = XL * 0.13 + i * 0.125
        if xa + 0.12 > x0 - 0.05: break
        zt = min(at(line, xa), at(line, xa + 0.118)) - 0.045
        if zt > 0.03: rbox(b, xa, xa + 0.118, -hw + 0.03, -hw + 0.055, -0.02, zt, cream if i % 2 else paint, 0.004, 'ub', 'z'); y_ = -hw + 0.055; b.face([(xa + 0.118, y_, -0.02), (xa, y_, -0.02), (xa, y_, zt), (xa + 0.118, y_, zt)], wd.dark, [(0, 0), (0, 0.118), (zt, 0.118), (zt, 0)], b.rn[-1])
    if big:                                                                    # banner under the high part, bent along the deck
        band = 0.34 if h < 1.3 else 0.46; xa = next(x for x in np.linspace(XL * 0.3, XL, 200) if at(line, x) - 0.235 - band > 0.13); xc = XL - 0.13; wb = (xc - xa) * 1.05; nt = 6; ho = eyelets(wb, band, nt); mt = tarpaulin(name + '_banner', title(1400, int(1400 * band / wb), RED, 'DİK İNİŞ', DEEP, sub=label), wb, band, ho, k=1.5); y = -hw - 0.050; lean = lambda x: math.atan2(at(line, x + 0.02) - at(line, x - 0.02), 0.04)

        def f(u, v): x = xa + (xc - xa) * u; k = lean(x); d = 0.225 + band * (1 - v); e_ = abs(math.sin(math.pi * u * (nt - 1))); return (x + math.sin(k) * d * 0.55, y - 0.012 * math.sin(math.pi * v) * (1 + 0.7 * math.sin(u * 15)), at(line, x) - d + 0.010 * e_ * ((1 - v) ** 5 - v ** 5))
        P.cloth2(b, f, (nt - 1) * 2, 2, mt, None, 0.007)
        for q in np.linspace(0.03 / wb, 1 - 0.03 / wb, nt): p, g = f(q, 0.94), f(q, 0.06); b.tube([(p[0], y - 0.008, p[2]), (p[0], -hw - 0.040, p[2] + 0.110)], 0.0034, wd.tie, 3); b.tube([(g[0], y - 0.008, g[2]), (g[0], -hw + 0.06, 0.045)], 0.0042, wd.rope, 3)
    else:
        bz = P.timber(name + '_side', '#b08a5c', 0.35, seed + 2, paint=CREAM, wear=0.55); xa, xc = xs[1] + 0.02, XL - 0.05
        for j in range(3):
            z0 = 0.075 + j * 0.118; x_ = next((x for x in np.linspace(xa, xc, 40) if at(line, x) - 0.20 > z0 + 0.10), None)
            if x_ is not None and xc - x_ > 0.3: rbox(b, x_, xc, -hw + 0.015, -hw + 0.040, z0, z0 + 0.108, bz, 0.004)
    for y, k in ((-hw - 0.042, 90), (hw + 0.042, -90)):
        for x in xs[1:]:
            with b.at(x=x, y=y, z=at(line, x) - 0.085, rx=k): turn(b, [(0.017, 0), (0.012, 0.007), (0, 0.009)], wd.dull, 6)
    for x, y, r, i in ((xs[-1] - 0.25, -hw - 0.02, 6, 1), (xs[-2] + 0.05, -hw - 0.02, -8, 2)) if big else ((xs[-1] - 0.2, -hw - 0.02, 5, 1),): sack(b, x, y, 0.055, r, wd.sack, 0.95, i)
    fl = pennon(name + '_flag', 0.58, 0.33, RED, 'mountain', CREAM, None, 1.8); fw = pennon(name + '_flagw', 0.58, 0.33, CREAM, 'bike', INK, RED, 1.8)
    for i_, (y, m) in enumerate(((hw + 0.075, fl), (-hw - 0.075, fw))): flag(b, XL - 0.10, y, h - 0.55, 1.55, m, wd.dull, Flutter(0.58, 0.33, seed + 7 * i_)); [b.box(XL - 0.122, XL - 0.078, y - 0.024, y + 0.024, h - 0.176 - 0.16 * i, h - 0.160 - 0.16 * i, wd.zinc2) for i in range(2)]
    b.extras = dict(kind='ramp', top=top(line), surf='wood', lip=round(h, 3), angle=angle, half=1.2); return b


def kicker_s(name='kicker_wood_s', seed=101): return kicker(name, 0.62, 17, seed, 'KOLAY')
def kicker_m(name='kicker_wood_m', seed=102): return kicker(name, 1.05, 25, seed, 'HAVALAN')
def kicker_l(name='kicker_wood_l', seed=103): return kicker(name, 1.50, 31, seed, 'BÜYÜK UÇUŞ')


# ---------------------------------------------------------------------------------------------------- gates
def lattice(b, p, q, s, m, thin, n, r=0.024, ends=True, sides=(0, 1, 2, 3), behind=0):
    """Aluminium truss as stages are built from: four tubes, a zigzag on every side that meets them at welded nodes, plates at the ends. behind: so many bars of the front stay away, a banner hangs before them."""
    M4, L = P.frame(p, q, (0, 0, 1) if abs(np.subtract(q, p)[2]) < 0.5 * np.linalg.norm(np.subtract(q, p)) else (1, 0, 0)); h = s / 2; C4 = ((-h, -h), (-h, h), (h, h), (h, -h))
    with b.at(m=M4):
        for y, z in C4: b.tube([(0, y, z), (L, y, z)], r, m, 5)
        for k in sides:
            (y0, z0), (y1, z1) = C4[k], C4[(k + 1) % 4]; o = 0.03; Q = [((o + (L - 2 * o) * i / n), *((y0, z0) if (i + k) % 2 else (y1, z1))) for i in range(n + 1)]
            for i in range(behind if k == 2 else 0, n): b.tube([Q[i], Q[i + 1]], r * 0.52, thin, 3)
        for e in (L,) if ends else ():
            b.box(e - 0.008, e + 0.008, -h - r, h + r, -h - r, h + r, m)


STRAPS = (0.155, 0.505, 0.845)                                                  # heights of the three straps of a pad, of its height


def pad(b, x, y, z0, z1, w, m, lock):
    """Foam pad with a tarpaulin skin around a post: soft square with round corners, drawn in where three straps hold it, a buckle on each; uv 0..1 around and up."""
    r = w * 0.30; ring_ = P.rrect(-w / 2, w / 2, -w / 2, w / 2, r, 2); c = np.array(ring_); k = len(c); zs = [(0.0, 0.965), (0.155, 0.925), (0.33, 1.02), (0.505, 0.925), (0.68, 1.02), (0.845, 0.925), (0.96, 0.985), (1.0, 0.83)]; rows = [[(x + p[0] * s, y + p[1] * s, z0 + (z1 - z0) * t) for p in c] for t, s in zs]; sid = b._sid(); ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(c, -1, 0) - c, axis=1))]); ln /= ln[-1]
    for j in range(len(rows) - 1):
        for i in range(k): e = (i + 1) % k; b.face((rows[j][i], rows[j][e], rows[j + 1][e], rows[j + 1][i]), m, ((ln[i], zs[j][0]), (ln[i + 1], zs[j][0]), (ln[i + 1], zs[j + 1][0]), (ln[i], zs[j + 1][0])), 0.5, False, sid)
    b.face(rows[-1], m, [(0.5, 0.99)] * k, 0.5)
    for t in STRAPS:                                                            # cam buckle: a flat steel housing with slanted sides
        z = z0 + (z1 - z0) * t; Y = y - w * 0.925 / 2; o = [(x + i * 0.041, Y + 0.002, z + j * 0.032) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; f = [(x + i * 0.034, Y - 0.017, z + j * 0.025) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; U = [(0.09, 0.11), (0.91, 0.11), (0.91, 0.89), (0.09, 0.89)]; O = [(0, 0), (1, 0), (1, 1), (0, 1)]; b.face(f, lock, U, 0.5)
        for i in range(4): j = (i + 1) % 4; b.face((o[i], o[j], f[j], f[i]), lock, (O[i], O[j], U[j], U[i]), 0.5)


def camlock(name='camlock', web='#c23a16'):
    """Buckle of a lashing strap, seen from the front (uv 0..1): housing of bright zinc, the strap going in left and right, the ribbed cam in the middle with the shadow below it."""
    W_ = C(web)

    def f(q):
        u, v = q.uv[:, 0] - 0.5, q.uv[:, 1] - 0.5; au, av = np.abs(u), np.abs(v); n = q.fbm(30, 3, 0.6, 5); c = sc(np.broadcast_to(C('#9ba0a3'), (q.n, 3)), 0.80 + 0.40 * n); slot = step(np.abs(au - 0.325), 0.085, 0.060) * step(av, 0.33, 0.29); c = mix(c, sc(np.broadcast_to(W_, (q.n, 3)), 0.42 + 0.35 * step(np.abs(au - 0.325), 0.05, 0.0)), slot); cam = step(au, 0.215, 0.195) * step(av, 0.41, 0.385); rib = 0.5 + 0.5 * np.cos((v + 0.1) * TAU * 5.5); c = mix(c, sc(np.broadcast_to(C('#c6cacc'), (q.n, 3)), 0.66 + 0.34 * rib * step(v, 0.30, 0.12) + 0.34 * step(v, 0.12, 0.30)), cam); shade = step(np.abs(u), 0.235, 0.205) * step(np.abs(v + 0.435), 0.050, 0.020); c = mix(c, C('#17181a'), shade * 0.85); c = mix(c, c * 1.25 + 0.02, step(np.maximum(au, av), 0.40, 0.47) * 0.6)
        return dict(c=sc(c, 1 - 0.35 * step(q.ao, 0.2, 0.95)), h=0.0020 * cam - 0.0025 * slot + 0.0006 * rib * cam, paint=0.0, rough=np.where(slot > 0.5, 0.9, 0.42).astype(np.float32))
    return dens(Mat(name, f, avg='#8d9295', rough=0.45, spec=0.9), 4.6)


def padskin(name, col, col2, icon='mountain', size=(1.25, 1.12), web='#c23a16'):
    """Print of a pad: two colours with a slanted border, the mark on the side that the rider sees, the three straps with their stitches and loose ends. The skin is drawn in under the straps:
    small folds run out of them, the foam bulges between them. uv: u around (0 = lower left corner of the front), v up."""
    w, h = 1400, 1250; im = canvas(w, h, col); d = ImageDraw.Draw(im); d.polygon([(0, h), (0, h * 0.70), (w * 0.27, h * 0.56), (w * 0.54, h * 0.70), (w * 0.80, h * 0.56), (w, h * 0.70), (w, h)], fill=col2); d.line([(0, h * 0.70), (w * 0.27, h * 0.56), (w * 0.54, h * 0.70), (w * 0.80, h * 0.56), (w, h * 0.70)], fill=CREAM, width=20); mid = int(w * 0.193)
    glyph(im, icon, (mid - 128, 312, mid + 128, 568), CREAM, 15); dark = lambda c, k: tuple(int(v * k) for v in ImageColor.getrgb(c))
    for j, t in enumerate(STRAPS):
        y = h * (1 - t); d.rectangle((0, y - 29, w, y + 29), fill=web); d.line([(0, y - 27), (w, y - 27)], fill=dark(web, 0.62), width=5); d.line([(0, y + 27), (w, y + 27)], fill=dark(web, 0.62), width=5)
        for s in (-14, 14): [d.line([(q, y + s), (q + 13, y + s)], fill=dark(web, 0.50) if web != CREAM else '#9a9484', width=4) for q in range(0, w, 24)]
        if j: q = mid + 10; n = (0, 125, 64)[j]; d.polygon([(q - 10, y + 30), (q + 46, y + 30), (q + 34, y + 38 + n), (q - 22, y + 38 + n)], fill=dark(col2 if t < 0.4 else col, 0.45)); d.polygon([(q, y + 28), (q + 54, y + 28), (q + 44, y + 28 + n), (q - 8, y + 28 + n)], fill=web); d.line([(q - 6, y + 18 + n), (q + 42, y + 18 + n)], fill=dark(web, 0.5), width=5)          # the loose end of the strap hangs out of the buckle
    m = tarpaulin(name, im, *size, [(9, 9)], 0.25, 1.2, 0.3, 2.3); skin_ = m.f; sd = sum(map(ord, name)) % 71

    def f(q):
        r = skin_(q); x, v = q.uv[:, 0] * size[0], q.uv[:, 1]; D = np.min([np.abs(v - t) for t in STRAPS], 0) * size[1]; out = np.clip(D - 0.026, 0, None); on = step(D, 0.028, 0.024); cr = np.exp(-out / 0.045) * (1 - on) * fbm(np.column_stack([x * 13, v * 1.6, x * 0 + sd]).astype(np.float32), 1, 2, 0.5, sd, ridged=True); r['h'] = r['h'] * (1 - on) + 0.020 * (1 - np.exp(-out / 0.040)) - 0.0050 * step(cr, 0.35, 0.95) * (1 - on) + on * (0.0045 + 0.0008 * np.sin(q.uv[:, 0] * w * 0.5)); r['c'] = sc(r['c'], (1 - 0.42 * np.exp(-out / 0.010) * (1 - on)) * (1 - 0.20 * step(cr, 0.4, 0.95))); return r
    m.f = f; return m


class Flutter:
    """One moment of a flag in the wind: it hangs on its pole at x = 0 and flies along x. Waves run through it and grow towards the free end, the upper and the lower edge are not in step. Every
    seed is another moment: other waves, other direction, more or less wind."""
    def __init__(s, L, H, seed, taper=0.14):
        r = np.random.default_rng(seed * 101 + 7); s.L, s.H, s.taper = L, H, taper; s.n = r.uniform(1.45, 2.15); s.ph = r.uniform(0, TAU); s.tw = r.uniform(0.45, 1.05) * (1 if r.random() < 0.55 else -1); s.big = math.radians(r.uniform(46, 64)); s.yaw = math.radians(r.uniform(-17, 17)); s.droop = r.uniform(0.05, 0.17) * L; s.lift = r.uniform(0.006, 0.018); s.p2 = r.uniform(0, TAU)

    def course(s, u, v): return s.big * (0.35 + 0.65 * min(1.0, u / 0.45)) * math.sin(TAU * s.n * u + s.ph + s.tw * (v - 0.5))

    def at(s, u, v):
        k = max(1, int(round(u * 48))); a = [s.yaw + s.course(u * (i + 0.5) / k, v) for i in range(k)] if u > 0 else []; x = sum(map(math.cos, a)) * s.L * u / k; y = sum(map(math.sin, a)) * s.L * u / k
        return np.array([x, y, (v - 0.5) * s.H * (1 - s.taper * u) - s.droop * u ** 1.7 + s.lift * math.sin(TAU * s.n * u + s.p2 + 1.6 * v) * u])


def pennon(name, w, H, col, mark='mountain', fg=CREAM, stripe=None, k=3.0):
    """Cloth of a flag, w × H metres (uv 0..1): sleeve for the pole, a small print, a stripe along the lower edge, hem with a double stitch, creases that run out of the upper corner, bleached and a little frayed at the free end."""
    px = 820; W_, H_ = int(w * px), int(H * px); im = canvas(W_, H_, col); d = ImageDraw.Draw(im); dark = tuple(int(v * 0.72) for v in ImageColor.getrgb(col))
    if stripe: d.rectangle((0, H_ * 0.80, W_, H_ * 0.90), fill=stripe)
    s = H_ * 0.56; glyph(im, mark, (int(W_ * 0.17), int(H_ * (0.12 if stripe else 0.20)), int(W_ * 0.17 + s * 1.12), int(H_ * (0.12 if stripe else 0.20) + s)), fg, int(H_ * 0.045)); d.rectangle((0, 0, 0.034 * px, H_), fill=dark); pic = P.art(im); sd = sum(map(ord, name)) % 83

    def f(q):
        u, v = np.clip(q.uv[:, 0], 0, 1), np.clip(q.uv[:, 1], 0, 1); x, y = u * w, v * H; c = S.sample(pic, u, v, False, 3.0)[:, :3]; n = q.fbm(6, 4, 0.6, sd); e = np.minimum(np.minimum(y, H - y), w - x); hem = step(e, 0.022, 0.019); st = step(np.abs(e - 0.017), 0.0026, 0.0012) + step(np.abs(x - 0.036), 0.0026, 0.0012); a = np.arctan2(H * 1.02 - y, x + 0.02); far = np.hypot(x, H - y); cr = fbm(np.column_stack([a * 5.5, far * 2.2, x * 0 + sd]).astype(np.float32), 1, 3, 0.55, sd, ridged=True); fold = step(cr, 0.55, 0.95) * step(far, 0.42, 0.05)
        c = sc(c, (0.90 + 0.18 * n) * (1 - 0.13 * hem) * (1 - 0.30 * np.clip(st, 0, 1)) * (1 - 0.16 * fold)); c = mix(c, c * 0.82 + 0.10, step(u, 0.75, 1.0) * 0.30 * step(n, 0.35, 0.65)); c = mix(c, c * C('#a39683'), step(q.ao, 0.3, 0.9) * 0.30); return dict(c=c, h=0.0040 * fbm(np.column_stack([x * 13, y * 6, x * 0 + sd]).astype(np.float32), 1, 3, 0.55, sd + 1) - 0.0035 * fold + 0.0012 * hem, paint=0.0, rough=0.92)
    return dens(Mat(name, f, avg=pic[..., :3].reshape(-1, 3).mean(0), rough=0.92, spec=0.08, soft=0.32), k)


def flag(b, x, y, z, h, cloth, m, F, nu=9):
    """Waving flag on a thin pole. F: its Flutter."""
    b.tube([(x, y, z), (x, y, z + h)], [0.015, 0.012], m, 4); Z = z + h - 0.02 - F.H / 2
    with b.moving(wind=lambda p: min(1.0, 0.7 * math.hypot(p[0] - x, p[1] - y) / F.L + 0.02)): P.cloth2(b, lambda u, v: F.at(u, v) + (x + 0.004, y, Z), nu, 1, cloth, None, 0.005)


def passage(names):
    """The rider passes right under a gate: more places of the camera than seen.json holds (72 for every model), so that no face is missing between two of them."""
    from bake import real
    L = [[x, y, z] for x in (-7.0, -5.0, -3.6, -2.6, -1.8, -1.1, -0.5, 0.1, 0.8, 1.8, 3.2, 6.0) for y in (-1.1, 0.2, 1.5, 2.8, 4.1) for z in (1.7, 2.7)]
    for n in names: real()[n] = [*real().get(n, []), *L]


def rideover(names):
    """The same for a kicker: the camera flies over it, looks back at it in the mirror and passes beside it."""
    from bake import real
    for n in names:
        XL = {'kicker_wood_s': 4.15, 'kicker_wood_m': 4.74, 'kicker_wood_l': 5.41}[n]; real()[n] = [*real().get(n, []), *[[x, y, z] for x in (-6.0, -4.0, -2.5, -1.0, 0.5, 2.0, 3.5, 5.0, 6.5, 9.0, 13.0) for y in (-1.2, 0.0, 1.2) for z in (2.6, 3.8)], *[[XL + d, y, 1.9] for d in (1.6, 4.0, 8.0) for y in (-1.5, 0.0, 1.5)]]


def underfoot(d):
    """The points of the picture of the kickers belong to the deck one rides on, not to what is below and behind it. -> factor per triangle"""
    n = d.fn; k = np.ones(len(n)); k[n[:, 2] > 0.75] = 1.2; k[n[:, 2] < -0.3] = 0.35; k[n[:, 0] > 0.6] = 0.55; dark = np.array([x.name in ('deck_gap', 'gar_dark') or 'tar' in x.name or 'dark' in x.name or x.name.endswith('_under') for x in d.mats])[d.mat]; return np.where(dark, np.minimum(k, 0.4), k)


def closeness(d, near=1.25, far=0.68, rear=0.62, **more):
    """Where the points of the picture of the gates go: the post beside the riding line passes close by the camera, the other one stands 3 m farther away, and backs are only seen in passing.
    more: factor for other models of the set. → factor per triangle"""
    c = d.V[d.tri].mean(1); k = np.ones(len(c)); low = c[:, 2] < 3.25; k[low & (c[:, 1] > 1.6)] = far; k[low & (c[:, 1] < -0.9)] = near; k[d.fn[:, 0] > 0.45] *= rear
    for i, n in enumerate(d.names): k = np.where(d.part == i, more[n], k) if n in more else k
    return k


def gate(name, seed, col, col2, text, icon, H=3.55, band=0.72):
    """Truss gate: padded posts on ballasted plates, a box truss between them with a stretched tarpaulin, long banners at the posts, pennants on top."""
    b = B(name, seed); wd = Yard(); al = galva('alu', '#b4babd', 0.30); c = (NEAR + FAR) / 2; half = (FAR - NEAR) / 2; web = RED if col == INK else CREAM; lock = camlock(name + '_lock', web); pm = padskin(name + '_pad', col, col2, icon, web=web)
    with across(b, 0, c):
        for s in (-1, 1):
            x = s * half; lattice(b, (x, 0, 1.10), (x, 0, H + band + 0.14), 0.22, al, al, 6, behind=4 if H < 3.6 else 3); rbox(b, x - 0.345, x + 0.345, -0.43, 0.43, 0.0, 0.026, wd.base, 0.007); pad(b, x, 0.0, 0.028, 1.16, 0.40, pm, lock)
            for dx, dy, r, i in ((-0.012, -0.325, 3 * s, 21), (0.010, 0.325, -5 * s, 24)): sack(b, x + dx, dy, 0.024, r, wd.sack, 1.0, i + 4 * s, nu=6 if dy < 0 else 5)
            w_, h_ = 0.42, 1.90; bn = canvas(420, 1900, col); d = ImageDraw.Draw(bn); d.polygon([(0, 1900), (0, 1560), (420, 1330), (420, 1900)], fill=col2); d.line([(0, 1545), (420, 1315)], fill=CREAM, width=22); glyph(bn, 'mountain', (90, 110, 330, 350), CREAM); t = canvas(1010, 270); write(t, text, (505, 139), 236, CREAM, 'BarlowCondensed-700i', spacing=6, max_width=980); bn.alpha_composite(t.rotate(90, expand=True), (78, 400)); ho = eyelets(w_, h_, 2, 3); vm = tarpaulin(name + '_post', bn, w_, h_, ho, 0.10, 1.0, 0.25, 2.8)
            f = tarp(b, (x - w_ / 2, -0.165, 1.28), (x + w_ / 2, -0.165, 1.28), (x + w_ / 2, -0.165, 1.28 + h_), (x - w_ / 2, -0.165, 1.28 + h_), vm, 2, 4, 0.012, 0.006, cell=3)
            for z in (1.255, 1.28 + h_ + 0.025): b.tube([(x - 0.25, -0.160, z), (x + 0.25, -0.160, z)], 0.013, al, 5, caps=True); [b.tube([(x + k * 0.11, -0.160, z), (x + k * 0.11, -0.105, z)], 0.009, al, 3) for k in (-1, 1)]
            ties(b, ho[:4], w_, h_, f, lambda u, v, x=x: (x + (u - 0.5) * 0.44, -0.150, 1.258 if v < 0.5 else 1.28 + h_ + 0.022), wd.tie)
        z0, z1 = H - 0.005, H + band + 0.035; lattice(b, (-half + 0.13, 0.0, H + 0.36), (half - 0.13, 0.0, H + 0.36), 0.20, al, al, 9, 0.020, False, (2, 3))
        for z in (z0, z1): b.tube([(-half + 0.11, -0.115, z), (half - 0.11, -0.115, z)], 0.021, al, 6); [b.tube([(x, -0.115, z), (x, -0.10, H + 0.36 + (0.1 if z > H + 0.3 else -0.1))], 0.012, al, 3) for x in np.linspace(-half + 0.4, half - 0.4, 4)]          # two rails in front of the truss: the tarpaulin is laced between them
        w_, h_ = 2 * half - 0.36, band - 0.035; nx = 11; ho = eyelets(w_, h_, nx, 1); hm = tarpaulin(name + '_head', title(3072, int(3072 * h_ / w_), col, text, col2, icon=icon), w_, h_, ho, 0.08, 1.0, 0.30, 3.6); y = -0.150; f = tarp(b, (-w_ / 2, y, H + 0.032), (w_ / 2, y, H + 0.032), (w_ / 2, y, H + 0.032 + h_), (-w_ / 2, y, H + 0.032 + h_), hm, nx, 2, 0.014, 0.013)
        ties(b, [o for i, o in enumerate(ho[:2 * nx]) if i % nx % 2 == 0], w_, h_, f, lambda u, v: ((u - 0.5) * w_, -0.128, z0 - 0.004 if v < 0.5 else z1 + 0.004), wd.tie)
        zt = H + band + 0.15; L, Hf = 0.60, 0.34; cl = [pennon(f'{name}_f{i}', L, Hf, *q) for i, q in enumerate(((RED, 'mountain', CREAM), (CREAM, 'bike', INK, RED), (INK, icon, CREAM, RED), (CREAM, 'mountain', RED, INK)))]
        for i in range(5): x = -half + 2 * half * i / 4; flag(b, x, 0.0, zt - 0.02 if i in (0, 4) else H + 0.46, 0.78 if i in (0, 4) else 1.02, cl[i % 4], al, Flutter(L, Hf, seed + 13 * i))
    b.extras = dict(kind='gate', posts=[NEAR, FAR], clear=round(H, 2)); return b


def checkpoint_gate(name='checkpoint_gate', seed=106): return gate(name, seed, INK, GREY, 'ARA NOKTA', 'bike')
def start_gate(name='start_gate', seed=107): return gate(name, seed, RED, DEEP, 'BAŞLA', 'mountain', 3.7)


def finish_arch(name='finish_arch', seed=105):
    """Inflated finish arch, opening 5.9 m wide and 3.9 m high: chambers with welded seams that gather the cloth, straps to sand sacks, a blower with its sleeve, a chequered line on the street."""
    b = B(name, seed); wd = Yard(); r0 = 0.40; H = 4.40; y0, y1 = FAR + 0.10, NEAR + 0.12; half = (y0 - y1) / 2; c = (y0 + y1) / 2
    path = [(-half, 0.0), (-half, 0.72), (-half, 1.44), (-half, 2.16), (-half, 2.88), (-half + 0.05, 3.50), (-half + 0.42, 4.08), (-half + 1.02, H)]; mid = [(x, H) for x in np.linspace(-half + 1.02, half - 1.02, 6)[1:-1]]; path = path + mid + [(-x, z) for x, z in path[::-1]]; J = np.array(path); fine = []
    for i in range(len(path) - 1): d = J[i + 1] - J[i]; fine += [(J[i], 0.905), (J[i] + d * 0.22, 1.02), (J[i] + d * 0.78, 1.02)]
    fine.append((J[-1], 0.905)); Pn = np.array([p for p, _ in fine]); ks = [k for _, k in fine]; im = canvas(4096, 560, RED); d = ImageDraw.Draw(im); R.checker(d, (0, 0, 840, 560), 4); R.checker(d, (3256, 0, 4096, 560), 4); write(im, 'FİNİŞ', (2048, 292), 524, CREAM, 'BarlowCondensed-700i', spacing=52, max_width=2160); pic = P.art(im); leg = canvas(512, 2048, RED); t = canvas(1520, 400); write(t, 'DİK İNİŞ', (760, 208), 340, CREAM, 'BarlowCondensed-700i', spacing=16, max_width=1440); leg.alpha_composite(t.rotate(90, expand=True), (56, 300)); lp = P.art(leg); base = P.plain('arch_base', RED, 0.42, 0.45, 0.45, vary=0.05, dirt=0.25); S0, S1 = J[:-1], J[1:]

    def f(q):
        r = base.f(q); c_ = r['c']; lx = c - q.y; col = np.broadcast_to(C(RED), (q.n, 3)).copy(); k = np.nonzero((np.abs(lx) < half - 1.05) & (q.z > H - 0.62))[0]
        if len(k): t = S.sample(pic, (lx[k] / (half - 1.05) + 1) / 2, np.clip((q.z[k] - (H - 0.355)) / 0.71, 0.01, 0.99), False, 2.4); col[k] = t[:, :3]
        a = np.nonzero((np.abs(lx) > half - 0.6) & (q.z > 0.74) & (q.z < 2.86))[0]
        if len(a): u = (np.abs(lx[a]) - half) * np.sign(lx[a]) / 0.72 + 0.5; t = S.sample(lp, np.clip(u, 0.01, 0.99), (q.z[a] - 0.74) / 2.12, False, 3.0); col[a] = np.where((q.NG[a, 0] < 0.2)[:, None], t[:, :3], col[a])
        px = np.where(lx > 0, half, -half); ang = np.arctan2(q.y - np.where(lx > 0, c - half, c + half), q.x)
        for z0, z1 in ((0.0, 0.70), (2.90, 3.50)): k = (np.abs(lx) > half - 0.7) & (q.z > z0) & (q.z < z1); ch = (np.floor(q.z / 0.18) + np.floor(ang / (math.pi / 5))) % 2; col = np.where(k[:, None], np.where((ch > 0)[:, None], C(INK), C(CREAM)), col)
        X = np.column_stack([lx, q.z]); best = np.full(q.n, 9.0); du = np.zeros(q.n); mid_ = np.zeros(q.n)                    # distance to the next seam along the tube
        for p, e in zip(S0, S1): v = e - p; L = np.linalg.norm(v); s = ((X - p) @ v) / L; off = np.linalg.norm(X - p - np.clip(s, 0, L)[:, None] * v / L, axis=1); k = off < best; best = np.where(k, off, best); du = np.where(k, np.minimum(np.abs(s), np.abs(L - s)), du)
        flat = np.abs(lx) < half - 1.05; a2 = np.where(flat | (q.z > 3.6), np.arctan2(q.z - H, q.x), ang); seam = step(du, 0.011, 0.004); pk = (0.5 + 0.5 * np.sin(a2 * 46 + 2.2 * np.sin(a2 * 9))) * np.exp(-(du - 0.01).clip(0) / 0.075) * step(du, 0.006, 0.02); st = step(np.abs(du - 0.022), 0.0030, 0.0012) * (np.sin(a2 * 300) > -0.3); del px, mid_
        tone = c_ / np.maximum(C(RED), 1e-3); col = sc(col * np.clip(tone, 0.5, 1.35), (1 - 0.40 * seam) * (1 - 0.16 * (1 - pk) * np.exp(-du / 0.07)) * (1 - 0.12 * st)); low = step(q.z + 0.12 * q.fbm(5, 3, 0.6, 4), 0.30, 0.04) * 0.45; col = mix(col, C('#8a7a64'), low); return dict(c=col, h=0.0075 * pk - 0.004 * seam + 0.004 * q.fbm(2.6, 3, 0.55, 8), paint=0.0, rough=np.full(q.n, 0.36, np.float32) + 0.3 * low)
    skinm = dens(Mat('arch_skin', f, avg=C(RED) * 0.9, rough=0.36, spec=0.45, coat=0.50, soft=0.10), 1.5); n = 12; rows = []
    for i in range(len(Pn)): t = unit(Pn[min(i + 1, len(Pn) - 1)] - Pn[max(i - 1, 0)]); nn = np.array([-t[1], t[0]]); r = r0 * ks[i]; rows.append([(Pn[i][0] + nn[0] * r * math.sin(a), r * math.cos(a), max(0.0, Pn[i][1] + nn[1] * r * math.sin(a))) for a in np.arange(n) * TAU / n])
    belt = P.plain('arch_belt', '#1a1b1e', 0.75, 0.2, dirt=0.4)
    with across(b, 0, c):
        skin(b, rows, skinm, True)
        for s in (-1, 1):
            x = s * half; b.box(x - 0.46, x + 0.46, -0.46, 0.46, -0.02, 0.018, wd.tar, 'u')
            for t in (-1, 1): b.tube([(x + s * 0.02, t * 0.395, 2.88), (x, t * 1.18, 0.10)], 0.0080, belt, 3); b.box(x + s * 0.02 - 0.03, x + s * 0.02 + 0.03, t * 0.395 - 0.012, t * 0.395 + 0.012, 2.80, 2.94, belt); sack(b, x - s * 0.02, t * 1.20, 0.0, 80 + 9 * t, wd.sack, 1.12, 3 + t + s, nu=6 if t < 0 else 5)
            for t in (-0.30, 0.30): b.tube([(x - 0.40, t, 0.02), (x - 0.40, t, 0.13)], 0.010, wd.dull, 4)
        fan = P.plain('blower', CREAM, 0.45, 0.4, 0.3, dirt=0.6); dk = P.plain('blowdark', '#1d1e21', 0.6, 0.3); x = -half - 0.15; b.tube([(x + 0.12, -0.33, 0.30), (x + 0.02, -0.48, 0.31), (x - 0.05, -0.66, 0.30)], [0.18, 0.155, 0.135], skinm, 12)
        with b.at(x=x - 0.05, y=-0.82, z=0.30, ry=90): turn(b, [(0.0, -0.13), (0.21, -0.13), (0.245, -0.105), (0.250, -0.08), (0.250, 0.08), (0.245, 0.105), (0.21, 0.13), (0.10, 0.13), (0.09, 0.10, dk), (0, 0.09, dk)], fan, 12); [b.tube([(0.140 + 0.045 * i) * np.array([math.cos(q), math.sin(q), 0]) + (0, 0, 0.134) for q in np.arange(8) * TAU / 8], 0.004, wd.dull, 3, closed=True) for i in range(1)]
        rbox(b, x - 0.26, x + 0.18, -1.00, -0.62, 0.0, 0.055, dk, 0.012, 'u'); b.tube([(x - 0.05, -1.04, 0.50), (x - 0.05, -0.82, 0.60), (x - 0.05, -0.60, 0.50)], 0.013, dk, 6); b.tube(spline([(x - 0.22, -0.9, 0.10), (x - 0.45, -1.02, 0.02), (x - 0.62, -0.75, 0.012), (x - 0.95, -0.82, 0.012)], 2), 0.007, belt, 3)
    m = R.over(S.asphalt('finline_g', '#77736c', cracks=0.0), 'finline', lambda q: [((q.n > 0) * np.ones(q.n), CREAM, 0.50), ((np.floor(q.x / 0.22 + 50) + np.floor(q.y / 0.22 + 50)) % 2, INK, 0.40)]); b.quad((-0.44, NEAR + 0.55, 0.022), (0.44, NEAR + 0.55, 0.022), (0.44, FAR - 0.45, 0.022), (-0.44, FAR - 0.45, 0.022), m)          # (at 12 mm it flickered with the street)
    b.extras = dict(kind='gate', posts=[NEAR, FAR], clear=3.95); return b


# ---------------------------------------------------------------------------------------------------- barriers, signs
def barrier(name='crowd_barrier', seed=110, col=RED, col2=DEEP, text='DİK İNİŞ'):
    """Steel crowd barrier, 2.5 m long: bent tube, bars, bridge feet of flat steel, hooks for the next one, a laced tarpaulin."""
    b = B(name, seed); wd = Yard(); z = wd.zinc2; L = 1.23; r = 0.15; arc = lambda cx, cz, a0: [(cx + r * math.cos(math.radians(a0 + 30 * i)), 0, cz + r * math.sin(math.radians(a0 + 30 * i))) for i in range(4)]; b.tube([*arc(L - r, 0.14 + r, -90), *arc(L - r, 1.10 - r, 0), *arc(-L + r, 1.10 - r, 90), *arc(-L + r, 0.14 + r, 180)], 0.0205, z, 5, closed=True)
    for x in np.linspace(-L + 0.17, L - 0.17, 14): b.tube([(x, 0, 0.14), (x, 0, 1.10)], 0.0080, z, 3)
    for x in (-L + 0.30, L - 0.30): b.box(x - 0.006, x + 0.006, -0.055, 0.055, 0.02, 0.20, z, 'u'); skin(b, [[(x - 0.022, y, q) for y, q in ((-0.33, 0.004), (-0.30, 0.012), (-0.06, 0.075), (0.06, 0.075), (0.30, 0.012), (0.33, 0.004))][::-1], [(x + 0.022, y, q) for y, q in ((-0.33, 0.004), (-0.30, 0.012), (-0.06, 0.075), (0.06, 0.075), (0.30, 0.012), (0.33, 0.004))][::-1]], z); [skin(b, [[(x + k * 0.022, y, q - 0.007) for y, q in ((-0.33, 0.007), (-0.30, 0.012), (-0.06, 0.075), (0.06, 0.075), (0.30, 0.012), (0.33, 0.007))][::-k], [(x + k * 0.022, y, q) for y, q in ((-0.33, 0.007), (-0.30, 0.012), (-0.06, 0.075), (0.06, 0.075), (0.30, 0.012), (0.33, 0.007))][::-k]], z) for k in (-1, 1)]
    for q in (0.42, 0.86): b.tube([(L + 0.018, 0, q), (L + 0.048, 0, q), (L + 0.048, 0, q - 0.07)], 0.008, z, 3)
    w, h, nx = 2 * L - 0.12, 0.79, 7; ho = eyelets(w, h, nx, 1); mt = tarpaulin(name + '_b', title(1800, int(1800 * h / w), col, text, col2), w, h, ho, 0.18, 1.0, 0.25, 2.2); f = tarp(b, (-w / 2, -0.032, 0.235), (w / 2, -0.032, 0.235), (w / 2, -0.032, 0.235 + h), (-w / 2, -0.032, 0.235 + h), mt, nx, 2, 0.016, 0.014)
    ties(b, [o for i, o in enumerate(ho[:2 * nx]) if i % nx % 2 == 0], w, h, f, lambda u, v: ((u - 0.5) * w, -0.020, 0.150 if v < 0.5 else 1.092), wd.tie); b.extras = dict(kind='prop', along='x'); return b


def barrier_dark(name='crowd_barrier_b', seed=111): return barrier(name, seed, INK, GREY, 'HAYDİ!')


def sign(name, seed, col, draw, text=None):
    """Race board screwed to a post with two battens, a strut behind it, a sand sack on the foot; it looks at the rider who comes from the left (turned 62° to the street)."""
    b = B(name, seed); wd = Yard(); im = poster(1000, 1000 if not text else 1229, col, lambda im, d: None); small = poster(700, 700 if not text else 860, col, lambda im, d: (draw(im, d), write(im, text, (350, 740), 150, CREAM, 'BarlowCondensed-700i', spacing=4, max_width=600) if text else None)); im.paste(small.resize(im.size, 3), (0, 0)); d = ImageDraw.Draw(im); d.rounded_rectangle((16, 16, im.size[0] - 17, im.size[1] - 17), 46, outline=CREAM, width=30); H = 0.74 if not text else 0.905; w = 0.74; pm = tarpaulin(name + '_p', im, w, H, [(9, 9)], 0.22, 0.12, 0.35, 2.2)
    with b.at(rot=-62):
        rbox(b, -0.035, 0.035, 0.0, 0.05, -0.15, 1.96, wd.frame, 0.006, 'u', 'z'); P.plate(b, -w / 2, w / 2, 1.94 - H, 1.94, -0.020, pm, 0.016, wd.dark, 0.035)
        for zz in (1.80, 2.06 - H): b.box(-0.34, 0.34, -0.003, 0.026, zz - 0.032, zz + 0.032, wd.dark, 'f')
        for x in (-0.30, 0.30):
            for zz in (1.80, 2.06 - H):
                with b.at(x=x, y=-0.020, z=zz, rx=90): turn(b, [(0.013, 0), (0, 0.006)], wd.dull, 6)
        beam(b, (0.0, 0.05, 0.95), (0.0, 0.46, 0.0), 0.05, 0.05, wd.dark, r=0.005); beam(b, (0.0, 0.02, 0.05), (0.0, 0.50, 0.05), 0.05, 0.05, wd.dark, r=0.005); sack(b, 0.02, 0.30, 0.075, 84, wd.sack, 0.95, seed)
    b.extras = dict(kind='prop', faces='left'); return b


def sign_jump(name='board_jump', seed=114): return sign(name, seed, RED, R._arrow('jump'), 'ATLAYIŞ')


def slalom(name='gate_pole_red', seed=116, col=RED, col2=DEEP):
    """Pair of gate poles on rubber feet with a cloth between them, as in a slalom."""
    b = B(name, seed); wd = Yard(); pm = P.plain(name + '_pole', col, 0.35, 0.5, 0.5, dirt=0.5); wm = P.plain('pole_white', CREAM, 0.4, 0.5, 0.4, dirt=0.5); ft = P.plain('pole_foot', '#232528', 0.8, 0.25, dirt=0.7); w, h = 0.70, 0.54; ho = eyelets(w, h, 3, 1, 0.026); im = poster(840, 648, col, lambda im, d: (d.polygon([(0, 648), (0, 470), (840, 250), (840, 648)], fill=col2), d.line([(0, 462), (840, 242)], fill=CREAM, width=20), glyph(im, 'mountain', (240, 90, 600, 450), CREAM)))
    with b.at(rot=-62):
        for x in (-0.36, 0.36): R.turn_at(b, x, 0, 0, [(0.155, 0), (0.152, 0.028), (0.060, 0.050), (0.034, 0.150), (0.018, 0.155)], ft, 10); [b.tube([(x + 0.012 * math.sin(z * 3), 0, z), (x + 0.012 * math.sin((z + .4) * 3), 0, z + 0.4)], 0.018, wm if i % 2 else pm, 6, caps=i == 4) for i, z in enumerate(np.arange(5) * 0.4)]
        with b.moving(wind=lambda p: 0.25 * math.sin(math.pi * min(1, max(0, (p[0] + 0.36) / 0.72)))): tarp(b, (-w / 2, 0, 1.28), (w / 2, 0, 1.28), (w / 2, 0, 1.28 + h), (-w / 2, 0, 1.28 + h), tarpaulin(name + '_c', im, w, h, ho, 0.12, 1.2, 0.1, 2.0), 3, 3, 0.030, 0.016, cell=3)
        for z in (1.32, 1.78): [b.box(x - 0.023, x + 0.023, -0.023, 0.023, z - 0.007, z + 0.007, wd.tie) for x in (-0.36, 0.36)]
    b.extras = dict(kind='prop', faces='left'); return b


# ---------------------------------------------------------------------------------------------------- tyres
TR, TI, TW = 0.310, 0.158, 0.172                                                # outer radius, radius of the hole, width of a tyre
TYRE = [(TI, 0.028), (TI + 0.020, 0.004), (TR - 0.055, 0.0), (TR - 0.011, 0.017), (TR, TW / 2), (TR - 0.011, TW - 0.017), (TR - 0.055, TW), (TI + 0.020, TW - 0.004), (TI, TW - 0.028)]
_L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(TYRE), axis=0).T))]); T0, T1 = float(_L[3]) - 0.003, float(_L[5]) + 0.003                 # where the tread begins and ends along the profile


def tyremat(name, paint=None, N=30, seed=0, dust=0.45, v0=0.0):
    """Old car tyre: blocks of tread with deep grooves and fine cuts, buttons at the shoulder, ribs and a bead on the side wall; paint: a coat of street paint, rubbed off the edges of the blocks."""
    base = C('#2b2c2f'); pc = None if paint is None else C(paint)

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1] + v0; w = T1 - T0; t = np.clip((v - T0) / w, -0.2, 1.2); on = step(v, T0 - 0.004, T0 + 0.004) * step(v, T1 + 0.004, T1 - 0.004); row = np.where(t < 0.24, 0, np.where(t < 0.5, 1, np.where(t < 0.76, 2, 3))); gl = np.min([np.abs(t - k) for k in (0.24, 0.5, 0.76)], 0) * w; a = u * N + 0.5 * (row % 2) + 0.9 * (t - 0.5) * np.where(row < 2, 1, -1); e = np.abs((a % 1) - 0.5) * 2; lat = step(e, 0.74, 0.84); groove = on * np.maximum(step(gl, 0.0058, 0.0036), lat); cut = on * step(np.abs(((a * 3) % 1) - 0.5) * 2, 0.88, 0.96) * (1 - groove)
        rad = np.hypot(0.5 - np.abs(t - 0.5), 0); s = np.where(v < T0, T0 - v, v - T1); side = (1 - on) * (s > 0); btn = side * step(np.abs(s - 0.012), 0.008, 0.006) * (np.abs(((u * N) % 1) - 0.5) < 0.27); rib = side * step(np.abs(s - 0.052), 0.014, 0.012) * (0.5 + 0.5 * np.cos(u * TAU * 150)); line_ = side * np.maximum(step(np.abs(s - 0.034), 0.0022, 0.001), step(np.abs(s - 0.074), 0.0026, 0.0012)); del rad
        n = q.fbm(9, 5, 0.64, 3 + seed); fi = q.fbm(60, 2, 0.5, 4 + seed); big = q.fbm(2, 4, 0.6, 7 + seed); c = sc(np.broadcast_to(base, (q.n, 3)), 0.78 + 0.42 * n); h = -0.0075 * groove - 0.0018 * cut + 0.0030 * btn + 0.0012 * rib + 0.0018 * line_; ro = np.full(q.n, 0.80, np.float32)
        if pc is not None: ch = step(0.62 * n + 0.38 * fi + q.edge * 0.14 + 0.10 * cut + 0.05 * btn + 0.04 * line_, 0.585, 0.635); k = (1 - ch) * (1 - 0.92 * groove); c = mix(c, sc(np.broadcast_to(pc, (q.n, 3)), (0.84 + 0.28 * big) * (1 - 0.25 * cut)), k * 0.97); ro = ro - 0.24 * k
        d = np.clip(step(q.z, 0.26, 0.0) * 0.40 + groove * 0.55 + step(q.ao, 0.2, 0.9) * 0.40 + step(big, 0.52, 0.74) * 0.25, 0, 0.8) * dust * 1.5; c = mix(c, sc(np.broadcast_to(C('#857660'), (q.n, 3)), 0.55 + 0.6 * fi), np.clip(d, 0, 0.65) * (1 - 0.45 * groove)); return dict(c=sc(c, 1 - 0.45 * groove), h=h, paint=0.0, rough=ro)
    return dens(Mat(name, f, avg=(base if pc is None else pc) * 0.8, rough=0.7, spec=0.35), 1.35)


def tyre(b, x, y, z, m, n=16, inside=None, squash=0.0, rot=0.0, outside=False):
    """One tyre lying on its side; inside: it is open above, one looks into it."""
    with b.at(x=x, y=y, z=z, rot=rot): turn(b, [(r, h * (1 - squash)) for r, h in (TYRE if not outside else TYRE[2:7])], m, n); inside and turn(b, [(TI, (TW - 0.030)), (TI + 0.055, TW * 0.62), (TI + 0.050, TW * 0.32), (TI, 0.030)], inside, n)


def ratchet(b, m, web):
    """Lashing ratchet, 12 cm, lying in front of the strap: frame, spool, handle."""
    for z in (-0.026, 0.026): b.box(-0.060, 0.060, -0.030, 0.004, z - 0.0025, z + 0.0025, m, 'b')
    b.tube([(-0.020, -0.018, -0.034), (-0.020, -0.018, 0.034)], 0.011, web, 6, caps=True); rbox(b, -0.005, 0.105, -0.046, -0.034, -0.022, 0.022, m, 0.004); b.tube([(0.105, -0.040, -0.030), (0.105, -0.040, 0.030)], 0.008, web, 4)


def tyre_wall(name='tyre_wall', seed=120):
    """Wall of painted tyres, 2.5 m long: four stacks, every tyre lies a little differently, two lashing straps with ratchets around them."""
    b = B(name, seed); r = b.r; tm = {(k, o): tyremat(f'tw_{k}{int(o)}', c, seed=i + 1, v0=float(_L[2]) if o else 0.0) for i, (k, c) in enumerate((('red', RED), ('white', CREAM), ('black', None))) for o in (False, True)}; inner = P.plain('tw_inside', '#1c1d1f', 0.9, 0.1, dirt=0.6); belt = P.plain('tw_belt', INK, 0.75, 0.2, vary=0.15, dirt=0.5); wd = Yard()
    for j in range(4):
        for i in range(4): m = tm['black' if i == 1 else ('red', 'white')[(i + j) % 2], i < 3]; tyre(b, -0.945 + 0.63 * j + r.uniform(-.014, .014), r.uniform(-.018, .018), i * 0.1722, m, 14, inner if i == 3 else None, 0.0, r.uniform(0, 360), i < 3)
    arc = [(-0.945 - 0.330 * math.sin(a), -0.330 * math.cos(a)) for a in np.linspace(math.pi, 0, 11)]; path = arc + [(-0.63, -0.334), (0.0, -0.336), (0.63, -0.334)] + [(-x, y) for x, y in arc[::-1]]
    for z in (0.262, 0.608):
        skin(b, [[(x, y, z - 0.024) for x, y in path], [(x * 1.002, y * 1.002, z + 0.024) for x, y in path]], belt, uv=(2.5, 0.05))
        with b.at(x=0.315 if z > 0.5 else -0.315, y=-0.336, z=z): ratchet(b, wd.zinc2, belt)
    b.extras = dict(kind='prop'); return b


# ---------------------------------------------------------------------------------------------------- straw
def straw(name='straw', seed=0, k=2.0, tie=0.214):
    """Side of a pressed bale: straight stalks as broad as a finger, laid across the bale by the press and crossing in layers, pale ones on golden ones on brown ones, with dark gaps; seams of the slices, two orange
    strings that cut in. uv: metres along the bale from its middle, metres around it (from 3 on: the two ends)."""
    pale, gold, old, gap, green = C('#f0dda9'), C('#d9b064'), C('#a97f42'), C('#4d351b'), C('#a7a35c')

    def f(q):
        u, v = q.uv[:, 0], q.uv[:, 1]; s = q.rnd * 13; end = v > 2.2; big = q.fbm(2.2, 3, 0.6, 7 + seed); tp = np.zeros(q.n, np.float32); tone_ = np.full(q.n, 0.1, np.float32); sd = np.zeros(q.n, np.float32)
        for j in range(8):                                                      # every patch of stalks has one direction, measured from its own middle, so that they stay straight
            p = np.column_stack([u + s + 0.37 * j, v + 0.23 * j]).astype(np.float32); _, _, r, ctr = cells(p, (0.30, 0.28, 0.26, 0.24, 0.22, 0.20, 0.18, 0.16)[j], 0.95, 11 + j + seed); d = p - np.asarray(ctr)[:, :2]; a = np.where(end, 0.0, math.pi / 2) + (r - 0.5) * (0.5, 0.7, 0.9, 1.2, 1.6, 2.0, 2.4, 3.1)[j] * np.where(end, 0.60, 1.0); ca, sa = np.cos(a), np.sin(a); x, y = d[:, 0] * ca + d[:, 1] * sa, d[:, 1] * ca - d[:, 0] * sa; w = (0.0125, 0.0120, 0.0115, 0.0110, 0.0105, 0.0100, 0.0095, 0.0090)[j]; ci = (r * 9973).astype(int); row = np.floor(y / w).astype(int); m = y / w - row - 0.5
            xs = x / 0.21 + rand(row, ci, seed=j) * 7; no = np.floor(xs); rr = rand(row, ci, no.astype(int), seed=31 + j + seed); hgt = np.where(rr > 0.18 + 0.075 * j + end * 0.20, 0.45 + 0.35 * rr + 0.13 * j, 0) * np.clip(1 - (2 * np.abs(m)) ** 3, 0, 1) * step(np.minimum(xs - no, 1 - xs + no), 0.0, 0.02); on = hgt > tp; tp = np.where(on, hgt, tp); tone_ = np.where(on, (rr * 7.3) % 1, tone_); sd = np.where(on, m, sd)
        h_ = np.clip(tp / 1.45, 0, 1); c = mix(mix(old, gold, step(tone_, 0.10, 0.36)), pale, step(tone_, 0.50, 0.88)); c = mix(c, green, (tone_ > 0.965) * 0.5); c = mix(c, pale, end * 0.45); c = mix(gap, c, step(h_, 0.02, 0.30));          # (the ends: layers that lie across the bale; crossing every way they looked like pressed board)
        c = sc(c, (0.80 + 0.34 * big) * (0.62 + 0.46 * step(h_, 0.25, 0.95)) * (1 + 0.30 * sd)); k_ = np.floor((u + 9) / 0.102); fl = np.abs((u + 9) / 0.102 - k_ - 0.5) * 2; fu = np.where(end, 0, step(fl, 0.86, 1.0) * (0.25 + 0.75 * rand((k_ + (fl > 0) * 0).astype(int), (q.rnd * 9973).astype(int), seed=5))); c = sc(c, 1 - 0.40 * fu)
        ds = np.where(end, 9.0, np.abs(np.abs(u) - tie)); st = step(ds, 0.0056, 0.0044); near = step(ds, 0.022, 0.005) * (1 - st); c = sc(c, 1 - 0.45 * near); c = mix(c, sc(np.broadcast_to(C('#d4552a'), (q.n, 3)), 0.78 + 0.30 * np.sin(v * 900 + u * 500)), st)
        c = sc(c, 1 - 0.45 * step(q.ao, 0.2, 0.95)); c = mix(c, C('#7a6a48'), step(q.z + 0.06 * (big - .5), 0.05, 0.0) * 0.45); return dict(c=c, h=0.0060 * h_ - 0.008 * fu - 0.010 * near + 0.004 * st, paint=0.0, rough=0.88)
    return dens(Mat(name, f, avg=gold * 0.75, rough=0.88, spec=0.14), k)


def wisps(seed, W_=0.42, H=0.17, m=70):
    """Picture of loose stalks that stand out of an edge."""
    s = G.Spray(W_, H, 460, seed); r = s.r
    for i in range(m):
        k = i / m; x = r.uniform(-W_ / 2 + 0.03, W_ / 2 - 0.03); a = r.normal(0, 0.62); L = r.uniform(0.035, 0.145) * (1.05 - 0.35 * abs(a)); e = np.array([x + math.sin(a) * L, math.cos(a) * L]); e[0] = np.clip(e[0], -W_ / 2 + 0.008, W_ / 2 - 0.008); e[1] = np.clip(e[1], 0.0, H - 0.006); mid = np.array([x, 0]) * 0.5 + e * 0.5 + r.normal(0, 0.006, 2); mid[1] = max(mid[1], 0.002); br = 0.62 + 0.45 * k; col = np.array(((0xef, 0xdc, 0xab), (0xd6, 0xae, 0x62), (0xe4, 0xc8, 0x86), (0xb0, 0x86, 0x46))[int(r.integers(4))]) * br; s.twig([(x, 0.0), mid, e], r.uniform(0.0016, 0.0024), r.uniform(0.0011, 0.0017), '#%02x%02x%02x' % tuple(int(v) for v in np.clip(col, 0, 255)))
    return s.done()


def bale(b, x, y, z, rot, m, tw, wi, L=1.0, W_=0.48, H=0.38, seed=0, loose=30, fine=True, seg=2):
    """Small square bale: ten slices of pressed straw, every one a little fatter or thinner than the next, two strings that cut in, worn round edges, wisps of loose stalks all along them."""
    r = np.random.default_rng(seed); sec = P.rrect(-W_ / 2, W_ / 2, 0.0, H, (0.018, 0.018, 0.055, 0.055), 3 if fine else seg); n = len(sec); cy = H / 2; per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(sec, -1, 0) - sec, axis=1))]); tie = (-L * 0.21, L * 0.21); xs = [-L / 2, -L / 2 + 0.018, -L / 2 + 0.055, -L * 0.355, -L * 0.265, *[t + e for t in tie[:1] for e in (-0.014, 0.0, 0.014)], -L * 0.145, -L * 0.05, L * 0.05, L * 0.145, *[t + e for t in tie[1:] for e in (-0.014, 0.0, 0.014)], L * 0.265, L * 0.355, L / 2 - 0.055, L / 2 - 0.018, L / 2]; xs = xs if fine else [v for i, v in enumerate(xs) if i not in (1, 3, 8, 11, 16, 18)]; rows = []; ph = r.uniform(0, TAU, 4)
    with b.at(x=x, y=y, z=z, rot=rot):
        for i, X in enumerate(xs):
            d = min(abs(X - t) for t in tie); end = L / 2 - abs(X); k = 1 + 0.030 * min(1, d / 0.10) - 0.070 * max(0, 1 - d / 0.022) - 0.10 * max(0, 1 - end / 0.055) ** 2 + r.uniform(-0.010, 0.010); row = []
            for j, (a, q) in enumerate(sec): e = 1 + 0.018 * math.sin(j * 1.7 + ph[0] + X * 9) + 0.012 * math.sin(j * 0.9 + X * 23 + ph[1]); row.append((X + (r.normal(0, 0.006) if end > 0.03 else 0), a * k * e, cy + (q - cy) * (k * e if q > 0.03 else 1.0)))
            rows.append(row)
        sid = b._sid(); rn = float(r.random())
        for i in range(len(xs) - 1):
            for j in range(n): k = (j + 1) % n; b.face((rows[i][j], rows[i + 1][j], rows[i + 1][k], rows[i][k]), m, ((xs[i], per[j]), (xs[i + 1], per[j]), (xs[i + 1], per[j + 1]), (xs[i], per[j + 1])), rn, True, sid)
        for i, s in ((0, -1), (len(xs) - 1, 1)):
            c = np.mean(rows[i], 0) + (s * 0.012, 0, 0); q = [tuple(c + (np.array(p) - c) * 0.55 + (s * 0.008, 0, 0)) for p in rows[i]]; e = lambda p: (p[1] * 0.93, p[2] + 3.0)
            for j in range(n): k = (j + 1) % n; A = (rows[i][j], rows[i][k], q[k], q[j]); b.face(A, m, [e(p) for p in A], rn, s < 0, sid + 1); b.face((q[j], q[k], tuple(c)), m, [e(q[j]), e(q[k]), e(c)], rn, s < 0, sid + 1)
        for t in tie: i = xs.index(t); fine and b.tube([(t, p[1] * 1.012, cy + (p[2] - cy) * 1.012) for p in rows[i]], 0.0048, tw, 3, closed=True)
        E = []                                                                   # wisps: along the four long edges, up the corners, around the ends, on the faces, on the ground
        for sy in (-1, 1): E += [((X, sy * W_ * 0.47, H * 0.95), (r.normal(0, .5), sy * 0.8, 0.9), (0, sy * 0.4, 1.0)) for X in np.linspace(-L * 0.42, L * 0.42, 5) + r.normal(0, 0.03, 5)]; E += [((X, sy * W_ * 0.50, r.uniform(0.06, H * 0.7)), (r.normal(0, .8), sy * 0.7, r.uniform(-0.5, 0.7)), (0, sy * 1.0, 0.3)) for X in r.uniform(-L * 0.42, L * 0.42, 4)]
        for sx in (-1, 1): E += [((sx * L * 0.485, Y, H * 0.94), (sx * 0.9, r.normal(0, .4), 0.75), (sx * 0.4, 0, 1.0)) for Y in (-0.13, 0.13)]; E += [((sx * L * 0.485, sy * W_ * 0.45, Z), (sx * 0.8, sy * 0.8, r.normal(0, .4)), (sx, sy * 0.4, 0.2)) for sy in (-1, 1) for Z in (0.12, 0.27)]; E += [((sx * L * 0.50, r.uniform(-0.14, 0.14), r.uniform(0.08, 0.28)), (sx * 0.7, r.normal(0, .6), r.normal(0, .6)), (sx, 0, 0.3))]
        E += [((r.uniform(-L * 0.4, L * 0.4), r.uniform(-0.15, 0.15), H * 1.005), (r.normal(0, 1), r.normal(0, 1), 0.45), (0, 0, 1)) for _ in range(4)]
        if z < 0.05: E += [((r.uniform(-L * 0.55, L * 0.55), s * (W_ * 0.5 + r.uniform(-0.02, 0.05)), 0.007), (r.normal(0, .7), s, 0.03), (0, 0, 1)) for s in (-1, -1, 1) for _ in range(2)]
        E = [E[i] for i in r.permutation(len(E))[:loose]]
        for p, d, nn in E: s = r.uniform(0.75, 1.15); d = unit(d); b.card(np.array(p) - d * 0.018 * (p[2] > 0.01), d, nn, 0.40 * s, 0.165 * s, wi, 'wisp', out=unit(nn), bend=r.uniform(-0.10, 0.16), seg=1)


def _straw(k=3.0): m = straw(k=k), P.plain('twine', '#d8622a', 0.8, 0.2), dens(G.twigs('straw_wisps', [wisps(40 + i) for i in range(6)], soft=0.82, rough=0.9, spec=0.1), 1.6); m[2].airy = True; return m          # (airy: loose stalks do not shade the bale, bake.py)
def hay(name='hay_bale', seed=118): b = G.Plant(name, seed); bale(b, 0, 0, 0, 0, *_straw(), 1.04, 0.50, 0.40, 3, 40, False); b.extras = dict(kind='prop'); return b


def hay_stack(name='hay_stack', seed=119):
    b = G.Plant(name, seed); wd = Yard(); m = _straw(); m[0].name = 'straw_stack'; m[0].dens = 1.3; m[2].name = 'straw_wisps_s'; m[2].dens = 1.0
    for i, (x, y, z, r) in enumerate(((-1.06, 0.02, 0, 3), (0.0, 0, 0, -2), (1.07, 0.03, 0, 4), (-0.55, 0.02, 0.378, -4), (0.52, 0.04, 0.378, 5), (-0.05, 0.03, 0.756, 14))): bale(b, x, y, z, r, *m, 1.02, 0.50, 0.38, i, 24, False, 1)
    flag(b, 1.2, 0.05, 0.36, 1.25, pennon('hay_flag', 0.58, 0.33, RED, 'mountain', CREAM, None, 1.0), wd.dull, Flutter(0.58, 0.33, seed)); b.extras = dict(kind='prop'); return b


CAMS = {'kicker_wood_s': [(-52, 20, 0.95), ((-2.2, 0.15, 1.75), (1.6, 0.0, 0.25))], 'kicker_wood_m': [(-52, 20, 0.95), ((-1.6, 0.15, 2.0), (2.2, 0.0, 0.5))], 'kicker_wood_l': [(-52, 20, 0.95), (-14, 8, 0.75), (150, 22, 0.95), ((-1.2, 0.2, 2.3), (2.6, 0.0, 0.7))], 'finish_arch': [(-62, 6, 0.95), ((-3.4, 0.6, 2.4), (0.0, 1.4, 3.6), 60)], 'checkpoint_gate': [(-62, 6, 0.95), ((-3.0, 0.4, 2.8), (0.0, 1.0, 3.5), 55)], 'start_gate': [(-62, 6, 0.95), ((-2.2, -1.0, 1.7), (0.0, -1.9, 1.3), 50)], 'hay_bale': [(-52, 22, 0.95), (-10, 12, 0.6)], 'tyre_wall': [(-52, 24, 0.9), (-10, 14, 0.5)], 'tree_plane': [(-55, 6, 0.95), (130, 10, 0.95), ((-3.0, -2.5, 1.7), (0.0, 0.0, 4.6), 60)], 'tree_fig': [(-55, 14, 0.95), (120, 30, 0.95)], 'planter_geranium': [(-40, 20, 1.0), (-15, 10, 0.55)], 'planter_lavender': [(-40, 22, 1.0), (-15, 10, 0.55)], 'planter_olive': [(-40, 14, 1.0), (140, 24, 0.7)]}          # views of the contact sheet


PROPS = {'kicker_wood_s': kicker_s, 'kicker_wood_m': kicker_m, 'kicker_wood_l': kicker_l, 'start_gate': start_gate, 'checkpoint_gate': checkpoint_gate, 'finish_arch': finish_arch, 'crowd_barrier': barrier, 'crowd_barrier_b': barrier_dark, 'board_jump': sign_jump, 'gate_pole_red': slalom,
         'tyre_wall': tyre_wall, 'hay_bale': hay, 'hay_stack': hay_stack}
