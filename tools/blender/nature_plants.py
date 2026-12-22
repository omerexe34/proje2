"""kit_plants.glb: grasses, ferns, flowers, shrubs, mushrooms, reeds and ivy of the nature kit. Run through nature.py, or while tuning:
    python tools/blender/nature_plants.py fern_a ...   writes tmp/nature/plants.glb with these props only."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nature_common import *
import nature_tex as tex
from nature_trees import Atlas, Crown, puff_card, fold_strip, dress, transfer, fib, UP

UPN = unit(np.array([0, 0, 1.0]))


# ------------------------------------------------------------------------------------------------------------ upright cards
def plate(A, key, foot, a, W, lean=0.25, curl=0.15, rows=2, bow=0.0, crop=(0.0, 1.0), mirror=False, sink=0.02, up=0.75):
    """An upright card with the side view of a plant. foot: ground point; a: azimuth of the side it leans to; W: width in metres;
    lean, curl: tilt at the foot and extra tilt at the top (radians); bow: how far the middle column bulges out (3 columns)."""
    rect = A.out[key][0]; H = W / (rect[2] - rect[0]) * (rect[3] - rect[1]); d = np.array([math.cos(a), math.sin(a), 0]); s = np.array([-d[1], d[0], 0]); c0, c1 = crop
    us = np.array([0.0, 0.5, 1.0]) if bow else np.array([0.0, 1.0]); vs = np.linspace(0, 1, rows + 1); P, UV, N, S = [], [], [], []; o = np.asarray(foot, float) - UP * sink; h = np.zeros(3)
    for i, v in enumerate(vs):
        if i: b = lean + curl * (v + vs[i - 1]) * 0.5; h = h + (d * math.sin(b) + UP * math.cos(b)) * H * (v - vs[i - 1])
        for u in us: q = c0 + (c1 - c0) * u; P.append(o + h + s * ((q - 0.5) * W) + d * bow * W * (1 - (2 * u - 1) ** 2)); UV.append(A.uv(key, 1 - q if mirror else q, v)); N.append(unit(UP * up + d * 0.45 + s * (u - 0.5) * 0.5)); S.append(v)
    g = Geo(np.array(P), grid_faces(rows + 1, len(us)), np.array(UV), np.array(N)); S = np.array(S); g.C[:, 3] = S ** 1.3; g.C[:, :3] = (0.50 + 0.50 * smooth(0.0, 0.55, S))[:, None]; return g


def clump(name, A, key, seed, W, n_in=3, n_out=5, spread=0.11, lean=(0.05, 0.42), size=(1.0, 0.72), rows=2, bow=0.0, tint=0.06, crop=None):
    """Tuft: a few upright cards crossing in the middle and smaller ones that lean outwards around them."""
    r = np.random.default_rng(seed); G = []; a0 = r.uniform(0, 3)
    for i in range(n_in + n_out):
        out = i >= n_in; a = a0 + (math.pi * i / max(n_in, 1) if not out else 2 * math.pi * (i - n_in) / n_out) + r.normal(0, 0.16); q = spread * (1.0 if out else 0.18) * r.uniform(0.8, 1.2); w = W * size[out] * r.uniform(0.9, 1.1)
        g = plate(A, key, (math.cos(a) * q, math.sin(a) * q, 0), a, w, lean[out] * r.uniform(0.7, 1.25) * (1 if out or i % 2 else -1), 0.22 if out else 0.10, rows, bow, (0, 1) if not crop or not out else crop[r.integers(len(crop))], bool(r.integers(2)))
        g.C[:, :3] *= np.array([1 + r.normal(0, tint), 1.0, 1 + r.normal(0, tint)]) * r.uniform(0.86, 1.0); G.append(g)
    g = merge(G); g.C[:, :3] = np.clip(g.C[:, :3], 0, 1); return Prop(name).add(A.name, g)


# ------------------------------------------------------------------------------------------------------------------- ferns
def patch(name, A, key, seed, W=0.70, up=5, ring=6, R=0.15, tint=0.05):
    """Tussock of meadow: a few upright strips crossing at all angles, closed off by a ring of low ones that lean outwards
    (seen from above they cover the feet of the others and the ground)."""
    r = np.random.default_rng(seed); G = []; a0, a1 = r.uniform(0, 6, 2)
    for i in range(up + ring):
        low = i >= up; k = i - up; b = a1 + k * 2 * math.pi / ring + r.normal(0, 0.16) if low else a0 + i * 2.39996
        q = R * r.uniform(0.75, 1.1) if low else R * 0.75 * math.sqrt(i / up) * r.uniform(0.8, 1.2); a = b + r.normal(0, 0.22) if low else a0 + i * math.pi / up * 1.0 + r.normal(0, 0.12)
        if not low and math.cos(a - b) < 0: a += math.pi
        g = plate(A, key, (math.cos(b) * q, math.sin(b) * q, -0.004), a, W * (r.uniform(0.60, 0.80) if low else r.uniform(0.80, 1.05)), r.uniform(0.62, 0.95) if low else 0.05 + 0.25 * q / R, 0.22 if low else 0.16, 1 if low else 2, mirror=bool(r.integers(2)), up=0.9)
        g.C[:, :3] *= np.array([1 + r.normal(0, tint), 1.0, 1 + r.normal(0, tint)]) * r.uniform(0.86, 1.0); G.append(g)
    g = merge(G); g.C[:, :3] = np.clip(g.C[:, :3], 0, 1); return Prop(name).add(A.name, g)


def fern(name, A, key, seed, n, L, e0, e1, rows=4, tint=0.06, inner=3):
    """Shuttlecock of arching fronds; young ones stand up in the middle."""
    r = np.random.default_rng(seed); G = []; rect = A.out[key][0]; a0 = r.uniform(0, 6)
    for i in range(n + inner):
        young = i >= n; a = a0 + 2 * math.pi * i / n + r.normal(0, 0.16) + (0.4 if young else 0); l = L * (r.uniform(0.86, 1.10) if not young else r.uniform(0.55, 0.72)); d = np.array([math.cos(a), math.sin(a), 0]); m = rows if not young else rows - 1; q = np.linspace(0, 1, 21)
        b0, b1 = (e0 + r.normal(0, 0.08), e1 + r.normal(0, 0.16)) if not young else (1.35, 0.55); e = b0 + (b1 - b0) * q ** 1.15; st = np.diff(q, prepend=0) * l; sw = r.normal(0, 0.20) * q; P = d * 0.02 + np.cumsum((np.outer(np.cos(e), d) + np.outer(np.sin(e), UP) + np.outer(sw, np.cross(UP, d))) * st[:, None], 0)
        t = np.linspace(0, 1, m) ** 0.9; P = np.stack([np.interp(t, q, P[:, k]) for k in range(3)], 1); T = unit(np.gradient(P, axis=0)); N = unit(np.cross(np.cross(T, UP), T)); N *= np.sign(N[:, 2:] + 1e-6); N = unit(N + np.cross(T, N) * r.normal(0, 0.18))
        g = fold_strip(A, key, P, N, l / (rect[2] - rect[0]) * (rect[3] - rect[1]) * r.uniform(0.95, 1.12), m, np.full(m, 0.30), mirror=bool(r.integers(2)), puff=0.5); rad = np.linalg.norm(g.P[:, :2], axis=1); g.N = unit(g.N * 0.6 + UP * 0.45 + g.P * [1, 1, 0] / max(L, 0.1) * 0.4)
        s = np.clip(np.linalg.norm(g.P - P[0], axis=1) / l, 0, 1); g.C[:, 3] = s ** 1.4; g.C[:, :3] = (0.46 + 0.54 * smooth(0.0, 0.5, s))[:, None] * np.array([1 + r.normal(0, tint), 1.0, 1 + r.normal(0, tint)]) * r.uniform(0.86, 1.0) * (np.array([1.0, 1.0, 0.85]) if young else 1); G.append(g)
    g = merge(G); g.C[:, :3] = np.clip(g.C[:, :3], 0, 1); return Prop(name).add(A.name, g)


# ------------------------------------------------------------------------------------------------------------------ shrubs
def stems(r, n, H, R, base=0.02, tips=3, sides=4, lean=0.5):
    """Bare stems that fan out from the ground."""
    g = []
    for i in range(n):
        a = i * 2.4 + r.normal(0, 0.3); d = np.array([math.cos(a), math.sin(a), 0]); q = lean * r.uniform(0.6, 1.2); P = smooth_path([d * 0.03 - UP * 0.05, d * (0.06 + R * q * 0.4) + UP * H * 0.35, d * R * q + UP * H * r.uniform(0.65, 0.85)], tips + 1); g.append(tube(P, np.linspace(base, base * 0.35, len(P)), sides, sway=0.25 * np.linspace(0, 1, len(P)) ** 1.5, cap=False))
    return g


def bush(name, A, keys, seed, H, R, lobes, n, size, n1, size1, squash=0.75, stem=(5, 0.016), radial=0.45, upright=0.3, droop=0.0, flowers=None, bark='T_bark', lift=0.20, tint=0.07, lo=0.34, zmin=0.06, wide=1.0, hue=(1, 1, 1), rough=0.13, shoots=None):
    """Rounded shrub of leaf cushions on a few stems. flowers = (sprite, count near, count far, size)."""
    r = np.random.default_rng(seed); L = [(np.array([0, 0, H * 0.50]), np.array([R * 0.70, R * 0.70, H * 0.44]))]
    for k, d in enumerate(fib(lobes * 2, seed)):
        if d[2] < -0.15 or len(L) > lobes: continue
        q = r.uniform(0.34, 0.50) * R; c = np.array([0, 0, H * 0.42]) + d * np.array([R * 0.62, R * 0.62, H * 0.42]) * r.uniform(1 - rough, 1 + rough); L.append((c, np.array([q * 1.1, q * 1.1, q * squash])))
    cr = Crown(L, (0, 0, H * 0.25), H, seed + 1); out = []
    for lod in (0, 1):
        p = Prop(name + ('_lod1' if lod else '')); cs = cr.cards(A, keys, (n, n1)[lod], (size, size1)[lod], radial=radial, zmin=zmin, inner=0.08, upright=upright, droop=droop, lift=lift, jitter=0.5, wide=wide)
        for g, k in cs: g.C[:, 3] = np.clip(0.15 + 0.65 * np.clip(g.P[:, 2] / H, 0, 1) ** 1.5, 0, 1)
        if shoots:                                                        # long shoots break the round outline
            m, l = shoots; key = keys[0]; rect = A.out[key][0]; f = []; q = np.random.default_rng(seed + 9)
            for i, d in enumerate(fib(m * 3, seed + 3)[:: 3 if not lod else 6]):
                d = unit(np.array([d[0], d[1], abs(d[2]) * 0.8 + 0.45])); S = l * q.uniform(0.75, 1.2) * (1.2 if lod else 1); g_ = unit(d * 0.55 + UP * q.uniform(0.35, 0.9) + q.normal(0, 0.12, 3)); c = np.array([0, 0, H * 0.45]) + d * np.array([R * 0.88, R * 0.88, H * 0.44]) + g_ * S * 0.18; n = unit(np.cross(g_, np.cross(UP + 0.01, g_)) + q.normal(0, 0.5, 3)); g = puff_card(A, key, c, g_, unit(n - g_ * (n @ g_)), S, S / (rect[2] - rect[0]) * (rect[3] - rect[1]) * 0.85, 0.16, bool(q.integers(2)))
                g.N = unit(g.N * 0.4 + d * 0.8); g.C[:, 3] = np.clip(0.2 + 0.7 * np.clip(g.P[:, 2] / H, 0, 1.2) ** 1.5, 0, 1); f.append((g, -8))
            cs = cs + f
        if flowers:                                                       # trusses sit on the outside of the crown, facing out and up
            key, m = flowers[0], flowers[1 + lod]; dirs = [d for d in fib(int(m * 1.9), seed + 5) if d[2] > -0.05][:m]; f = []
            for d in dirs:
                c, q = max(L, key=lambda l: ((l[0] + l[1] * d) @ d)); pos = c + q * unit(d + r.normal(0, 0.25, 3)) * 1.02; o = unit(d + UP * 0.45 + r.normal(0, 0.15, 3)); S = flowers[3] * r.uniform(0.85, 1.15) * (1.25 if lod else 1); g = boss(A, key, pos, o, S, r.uniform(0, 6), 3 if not lod else 2)
                g.C[:, 3] = 0.15 + 0.65 * min(pos[2] / H, 1) ** 1.5; f.append((g, -9))
            cs = cs + f
        if stem and not lod: p.add(bark, merge(stems(r, stem[0], H, R, stem[1])))
        elif stem: p.add(bark, merge(stems(np.random.default_rng(seed), 3, H, R, stem[1] * 1.2, tips=1, sides=3)))
        if not lod: dress(p, A.name, cs, r, bark, dist=H * 0.8, lo=lo, tint=tint, op=0.42, wlo=0.4); p.parts[A.name].C[:, :3] *= hue; base = p
        else: p.add(A.name, merge([g for g, _ in cs])); transfer(p, base)
        out.append(p)
    return out


def boss(A, key, p, o, S, turn, n=3):
    """Flower truss: n cards at right angles through one centre, so that it stays round from every side. Shaded like a ball."""
    x = unit(np.cross(o, UP + 0.01)); x = x * math.cos(turn) + np.cross(o, x) * math.sin(turn); y = np.cross(o, x); c = p + o * S * 0.16; G = []
    for i, (u, v) in enumerate(((x, y), (x, o), (y, o))[:n]):
        q = 0.5 * S * (1.0 if not i else 0.94); m = c + (o * S * 0.10 if not i else 0); V = np.array([m - u * q - v * q, m + u * q - v * q, m + u * q + v * q, m - u * q + v * q]); g = Geo(V, [[0, 1, 2], [0, 2, 3]], np.array([A.uv(key, *t) for t in ((0, 0), (1, 0), (1, 1), (0, 1))]), unit(V - c + o * S * 0.30)); g.C[:, :3] = (0.70 + 0.30 * smooth(-0.4, 0.3, (V - c) @ o / S))[:, None]; G.append(g)
    return merge(G)


# -------------------------------------------------------------------------------------------------------------- mushrooms
def lathe(prof, n, c, tilt=(0, 0), colors=None):
    """Body of revolution from a list of (radius, height)."""
    prof = np.asarray(prof, float); a = np.linspace(0, 2 * math.pi, n + 1); V = np.array([[q * math.cos(b), q * math.sin(b), h] for q, h in prof for b in a]); g = Geo(V, grid_faces(len(prof), n + 1), np.column_stack([V[:, 0], V[:, 2]]))
    for k in range(len(prof)): i, j = k * (n + 1), k * (n + 1) + n; g.N[i] = g.N[j] = unit(g.N[i] + g.N[j])
    if ((g.N * (V - V.mean(0))).sum()) < 0: g.F = g.F[:, ::-1]; g.N = -g.N
    bad = np.linalg.norm(np.cross(g.P[g.F[:, 1]] - g.P[g.F[:, 0]], g.P[g.F[:, 2]] - g.P[g.F[:, 0]]), axis=1) < 1e-10; g.F = g.F[~bad]
    if colors is not None: g.C[:, :3] = np.repeat(np.array(colors), n + 1, 0)
    M = rot((0, 1, 0), tilt[0]) @ rot((1, 0, 0), tilt[1]); return g.transform(M, c)


def mushrooms(name, seed=5):
    """Fly agarics of different age. T_plaster is nearly white, so the vertex colours give the paint."""
    r = np.random.default_rng(seed); G = []; red, dark, white, gill, foot = hexlin('#d42a12'), hexlin('#a81a0c'), hexlin('#fbf4e6'), hexlin('#efe2c6'), hexlin('#d9c9a6')
    for x, y, h, R, open_, n in ((0.0, 0.0, 0.150, 0.070, 1.0, 9), (0.115, 0.035, 0.105, 0.052, 0.75, 8), (-0.095, 0.05, 0.085, 0.046, 0.55, 7), (0.055, -0.085, 0.058, 0.034, 0.30, 6), (-0.055, -0.075, 0.036, 0.024, 0.1, 6)):
        t = (r.normal(0, 0.10), r.normal(0, 0.10)); q = R * 0.17; c = np.array([x, y, 0]); G.append(lathe([(q * 1.75, -0.02), (q * 1.55, h * 0.16), (q, h * 0.45), (q * 0.9, h * 0.98)], max(5, n - 4), c, t, [foot * 0.55, foot * 0.9, white, white * 0.8]))
        if open_ > 0.5: G.append(lathe([(R * 0.40, h * 0.64), (q * 1.02, h * 0.76)], max(5, n - 4), c, t, [white * 0.85, white]))      # ring
        k = 0.30 + 0.38 * (1 - open_); top = np.array([0, 0, h]); cap = [(0.0, R * k + R * 0.30), (R * 0.42, R * k * 0.92 + R * 0.27), (R * 0.80, R * k * 0.55 + R * 0.20), (R, R * 0.06 - R * 0.35 * (1 - open_)), (R * 0.90, -R * 0.06 - R * 0.45 * (1 - open_)), (q, R * 0.10)]
        M = rot((0, 1, 0), t[0]) @ rot((1, 0, 0), t[1]); G.append(lathe([(a, b + h) for a, b in cap], n, c, t, [red, red, red, dark, gill * 0.95, gill * 0.45]))
        P = np.array(cap[:4]); m = {9: 11, 8: 8, 7: 6}.get(n, 4)                                # white warts
        for i in range(m):
            u = math.sqrt((i + 0.4) / m) * 0.93; a = i * 2.4 + r.normal(0, 0.25); rr = u * R; z = np.interp(rr, P[:, 0], P[:, 1]); sl = (np.interp(rr + 1e-3, P[:, 0], P[:, 1]) - z) / 1e-3; o = unit(np.array([-sl * math.cos(a), -sl * math.sin(a), 1.0])); p0 = np.array([rr * math.cos(a), rr * math.sin(a), z + h]) + o * R * 0.012; s = R * r.uniform(0.10, 0.15) * (1.1 - 0.4 * u); X = unit(np.cross(o, [0.3, 1, 0.1])); Y = np.cross(o, X)
            V = np.array([p0 + (X * math.cos(b) + Y * math.sin(b)) * s - o * R * 0.02 for b in np.arange(4) * 1.5708 + r.uniform(0, 1.5)] + [p0 + o * s * 0.55]) @ M.T + c; g = Geo(V, [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], V[:, :2]); g.N = unit(V - (p0 @ M.T + c - (M @ o) * s * 0.8)); g.C[:, :3] = white; G.append(g)
    g = merge(G); g.orient(); ao = ray_ao(g.P, g.N, [(g.P, g.F, 1.0)], dist=0.12, samples=40, bias=0.004, up=0.4, ground=0.0); g.C[:, :3] = np.clip(g.C[:, :3] * (0.35 + 0.70 * ao)[:, None], 0, 1); return Prop(name).add('T_plaster', g)


# ------------------------------------------------------------------------------------------------------------- reeds, ivy
def reeds(name, A, seed=3, n=9, L=2.05):
    """Stand of reeds: upright strips around a centre, tops nodding."""
    r = np.random.default_rng(seed); G = []; rect = A.out['reeds_a'][0]
    for i in range(n):
        a = i * 2.4 + r.normal(0, 0.3); d = np.array([math.cos(a), math.sin(a), 0]); q = 0.04 + 0.24 * math.sqrt(i / n); l = L * r.uniform(0.82, 1.08); lean = r.uniform(0.02, 0.12); t = np.array([0, 0.40, 0.75, 1.0]); P = d * q + np.outer(t * l, UP) + np.outer(lean * l * t + 0.10 * l * t ** 3, d) - UP * 0.03; s = np.array([-d[1], d[0], 0]); b = r.uniform(-0.8, 0.8); s = s * math.cos(b) + d * math.sin(b); W = l / (rect[2] - rect[0]) * (rect[3] - rect[1]) * 1.05; V = np.stack([P - s * W / 2, P + s * W / 2], 1).reshape(-1, 3)
        fl = r.integers(2); UV = np.stack([A.uv('reeds_a', t * 0.985, np.full(4, float(fl))), A.uv('reeds_a', t * 0.985, np.full(4, 1.0 - fl))], 1).reshape(-1, 2); N = np.stack([unit(UP * 0.6 + d * 0.4 - s * 0.5)[None].repeat(4, 0), unit(UP * 0.6 + d * 0.4 + s * 0.5)[None].repeat(4, 0)], 1).reshape(-1, 3)
        g = Geo(V, grid_faces(4, 2), UV, N); tt = np.repeat(t, 2); g.C[:, 3] = tt ** 1.5; g.C[:, :3] = (0.5 + 0.5 * smooth(0, 0.4, tt))[:, None] * r.uniform(0.85, 1.0); G.append(g)
    return Prop(name).add(A.name, merge(G))


def ivy(name, A, seed=8, W=1.5, H=1.9):
    """Ivy that climbs a wall: the wall is the plane y = 0, the leaves come towards the camera (-Y in Blender, +Z in the game)."""
    r = np.random.default_rng(seed); G = []; F = np.array([0, -1.0, 0]); jobs = []
    for i, (x, h) in enumerate(((0.0, 1.0), (-0.32, 0.72), (0.34, 0.82), (-0.60, 0.42), (0.62, 0.36))):       # vines, tallest in the middle
        z = 0.02; a = r.normal(0, 0.1); px = x * W * 0.62
        while z < h * H - 0.18: jobs.append((px, z, a, r.uniform(0.62, 0.74))); z += r.uniform(0.24, 0.32); px += math.sin(a) * 0.12 + r.normal(0, 0.05); a = np.clip(a + r.normal(0, 0.35) + (0.10 if x > 0 else -0.10 if x < 0 else 0), -0.8, 0.8)
    for k, (x, z, a, S) in enumerate(jobs):
        g_ = unit(np.array([math.sin(a), -0.10, math.cos(a)])); f = unit(F + np.array([r.normal(0, 0.18), 0, 0.10 + r.normal(0, 0.15)])); f = unit(f - g_ * (f @ g_)); rect = A.out['ivy_a'][0]; p = np.array([x, -0.055 - 0.05 * r.random() - 0.04 * math.exp(-(x / 0.35) ** 2), z + S * 0.42])
        G.append((puff_card(A, 'ivy_a', p, g_, f, S, S / (rect[2] - rect[0]) * (rect[3] - rect[1]) * 1.05, 0.22, bool(r.integers(2))), k))
    for g, k in G: g.P[:, 1] = np.minimum(g.P[:, 1], -0.004); c = g.P.mean(0); g.N = unit(F * 0.75 + UP * 0.25 + (g.P - c) * 1.2 + g.N * 0.2); g.C[:, 3] = np.clip(0.10 + 0.25 * np.clip(-g.P[:, 1] / 0.12, 0, 1), 0, 1)
    g = merge([g for g, _ in G]); wall = (np.array([[-3, 0, -1], [3, 0, -1], [3, 0, 4], [-3, 0, 4.0]]), np.array([[0, 1, 2], [0, 2, 3]]), 1.0); ao = ray_ao(g.P + F * 0.01, g.N, [(g.P, g.F, 0.45), wall], dist=0.4, samples=30, bias=0.02, up=0.4)
    t = np.concatenate([np.tile(np.array([1 + r.normal(0, 0.06), 1, 1 + r.normal(0, 0.06)]) * r.uniform(0.86, 1.0), (len(q.P), 1)) for q, _ in G]); g.C[:, :3] = np.clip((0.42 + 0.62 * ao)[:, None] * t, 0, 1); return Prop(name).add(A.name, g)


def thistle(name, A):
    r = np.random.default_rng(4); G = [plate(A, 'thistle_a', (0, 0, 0), a, 0.52 * s, l, 0.05, 2, 0.05, sink=0.01) for a, s, l in ((0.3, 1.0, 0.04), (0.3 + 1.05, 0.93, -0.05), (0.3 + 2.1, 0.86, 0.05))]
    g = merge(G); g.C[:, :3] = np.clip(g.C[:, :3] * 1.05, 0, 1); return Prop(name).add(A.name, g)


# ------------------------------------------------------------------------------------------------------------------- props
def props_of(name, at):
    G, F, S = (lambda: at('LEAF_grass')), (lambda: at('LEAF_flower')), (lambda: at('LEAF_shrub')); HALF = ((0.0, 0.62), (0.38, 1.0))
    return {
        'grass_a': lambda: [patch(name, G(), 'grass_a', 1, 0.74)],
        'grass_b': lambda: [patch(name, G(), 'grass_b', 2, 0.70)],
        'grass_dry_a': lambda: [patch(name, G(), 'grass_dry_a', 3, 0.74)],
        'grass_dry_b': lambda: [patch(name, G(), 'grass_dry_b', 4, 0.70)],
        'flowers_yellow': lambda: [clump(name, F(), 'flowers_yellow', 5, 0.54, 3, 5, 0.12, (0.08, 0.42), (1.0, 0.80))],
        'flowers_white': lambda: [clump(name, F(), 'flowers_white', 6, 0.56, 3, 5, 0.13, (0.08, 0.48), (1.0, 0.82))],
        'flowers_purple': lambda: [clump(name, F(), 'flowers_purple', 7, 0.48, 3, 5, 0.11, (0.06, 0.34), (1.0, 0.80))],
        'thistle_a': lambda: [thistle(name, F())],
        'fern_a': lambda: [fern(name, S(), 'fern_a', 11, 8, 0.74, 1.12, -0.50, 4, inner=2)],
        'fern_b': lambda: [fern(name, S(), 'fern_b', 12, 7, 0.55, 1.22, -0.25, 4, inner=2)],
        'shrub_a': lambda: bush(name, S(), ('hazel_a',), 21, 1.30, 0.86, 8, 100, 0.60, 30, 0.98, stem=(6, 0.016), upright=0.55, lo=0.20, hue=(0.84, 0.82, 0.76), rough=0.30, shoots=(15, 0.70)),
        'shrub_b': lambda: bush(name, S(), ('juniper_a',), 22, 0.62, 0.78, 8, 104, 0.52, 30, 0.86, stem=(5, 0.018), upright=0.55, radial=0.7, squash=0.7, lift=0.16, zmin=0.03, lo=0.36, wide=1.1, hue=(1.0, 0.95, 0.72)),
        'shrub_dry_a': lambda: [dry_shrub(name, S())],
        'rhododendron_a': lambda: bush(name, S(), ('rhodo_leaves',), 24, 1.50, 1.05, 10, 128, 0.47, 34, 0.82, stem=(6, 0.024), radial=0.0, upright=0.25, flowers=('rhodo_bloom', 24, 13, 0.25), lift=0.30, lo=0.30),
        'mushroom_a': lambda: [mushrooms(name)], 'reeds_a': lambda: [reeds(name, G())], 'ivy_a': lambda: [ivy(name, S())],
    }[name]()


def dry_shrub(name, A):
    """Thorny steppe shrub: twig cards that radiate from the root."""
    r = np.random.default_rng(23); G = []
    for i, d in enumerate(fib(38, 3)):
        if d[2] < 0.02: continue
        d = unit(d * [1, 1, 0.9] + r.normal(0, 0.12, 3)); S = r.uniform(0.50, 0.66); f = unit(np.cross(d, r.normal(size=3))); f = f if f[2] > 0 else -f; rect = A.out['dry_a'][0]; g = puff_card(A, 'dry_a', d * S * 0.50 + UP * 0.01, d, f, S, S / (rect[2] - rect[0]) * (rect[3] - rect[1]), 0.10, bool(r.integers(2)))
        rad = np.linalg.norm(g.P, axis=1) / 0.65; g.N = unit(unit(g.P + UP * 0.2) * 0.7 + UP * 0.3); g.C[:, 3] = np.clip(rad, 0, 1) ** 1.5 * 0.6; g.C[:, :3] = (0.45 + 0.55 * smooth(0.1, 0.8, rad))[:, None] * r.uniform(0.82, 1.0); G.append(g)
    return Prop(name).add(A.name, merge(G))


ALL = ['fern_a', 'fern_b', 'grass_a', 'grass_b', 'grass_dry_a', 'grass_dry_b', 'flowers_yellow', 'flowers_white', 'flowers_purple', 'shrub_a', 'shrub_b', 'shrub_dry_a',
       'rhododendron_a', 'mushroom_a', 'thistle_a', 'reeds_a', 'ivy_a']


def build(names):
    cache = {}; out = []

    def at(k):
        if k not in cache: cache[k] = Atlas(k)
        return cache[k]
    for n in names:
        t = time.time(); ps = props_of(n, at); out += ps; print(f"{n}: {' / '.join(str(p.tris) for p in ps)} tris, {time.time() - t:.1f} s", flush=True)
    return out, tex.images({m for p in out for m in p.parts})


if __name__ == '__main__':
    props, img = build([a for a in sys.argv[1:] if a[0] != '-'] or ALL)
    write_glb(os.path.join(ROOT, 'tmp', 'nature', 'plants.glb'), props, img)
