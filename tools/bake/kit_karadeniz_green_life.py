"""Karadeniz kit "karadeniz_green", part 4: people and animals. Bodies, hands, heads and falling cloth come from the spectators (kit_crowd_*.py); new are the
clothes of the Black Sea coast (peştamal, zıpka, sash, kukula, rubber boots), the basket on the back, the kemençe, and the cow and the sheep."""
import math
import numpy as np
import kit_crowd_bake as KB
import kit_crowd_body as K
import kit_crowd_people as KP
import kit_crowd_wear as W
from kit_crowd_bake import Part
from kit_crowd_body import F32, Build, Sweep, V, box, capsule, ellipsoid, mesh, nrm, plane, rot_axis, smax, smin, sphere, step
from kit_crowd_cast import WOMAN, cardigan, hang, pose, pullover, shirt, skirt, slacks, tee, under, waistcoat
from kit_crowd_head import Face, Head
from look import lin
from noise import cells, fbm

AR = lambda P: np.asarray(P, F32)
def mixc(a, b, t): return a + (np.asarray(b, F32) - a) * np.clip(t, 0, 1).astype(F32)[:, None]


# ------------------------------------------------------------------------------------------------ patterns (they join the patterns of kit_crowd_wear)
STRIPES = ((.000, '#7d1f28'), (.050, '#17130f'), (.062, '#e9dfc9'), (.070, '#17130f'), (.082, '#b8352b'), (.106, '#17130f'), (.112, '#e2a63a'), (.118, '#17130f'), (.130, '#e9dfc9'), (.137, '#7d1f28'))
def pestamal(hz, k, stripes=STRIPES, period=.160, length=-.62, across=False, band='#17130f'):
    """The striped cloth that women of the coast wrap round the waist."""
    x = np.array([s[0] for s in stripes]); cs = np.array([lin(s[1]) for s in stripes])
    def f(Q, X, N):
        P = AR(Q['P']); z = (P[:, 2] - hz) / k; az = np.arctan2(P[:, 1], P[:, 0]); g = fbm(P, 90, 2, .5, 3); big = fbm(P, 7, 3, .55, 5); u = (z if across else az * .215) % period; c = cs[np.clip(np.searchsorted(x, u, 'right') - 1, 0, len(x) - 1)]; e = z - length; c = np.where((e < .050)[:, None], lin(band), c); c = np.where(((e > .018) & (e < .026) | (e > .036) & (e < .042))[:, None], lin('#e9dfc9'), c)
        rib = np.sin(z * 2600) * .5 + .5; c = c * (.88 + .10 * g + .06 * rib + .22 * (big - .5))[:, None]; return np.clip(c, .004, .85), g * .0004, np.full(len(P), .84, F32)
    return f


def velvet(hz, k, color='#6d1730', trim='#d8b04a', hem=-.72, end=.53, flowers=''):
    """Festive dress: dark cloth with golden braid at the hem and a small pattern."""
    c0 = lin(color)
    def f(Q, X, N):
        P = AR(Q['P']); z = (P[:, 2] - hz) / k; az = np.arctan2(P[:, 1], P[:, 0]); g = fbm(P, 90, 2, .5, 3); big = fbm(P, 7, 3, .55, 5); c = np.tile(c0, (len(P), 1)); on = Q['on'] > .5; s = Q['s'] / k; e = np.where(on, end - s, z - hem); zz = (az * .21 * 40 % 1 - .5) * .012
        c = np.where(((np.abs(e - .035 - zz) < .0038) | (np.abs(e - .056) < .0035) | (np.abs(e - .014) < .004))[:, None], lin(trim), c)
        if flowers: f1, _, r, _ = cells(np.stack([np.where(on, P[:, 0], az * .21), P[:, 2], 0 * z], 1).astype(F32), .070, .8, 5); c = np.where(((f1 < .0150) & (e > .07))[:, None], lin(flowers), c); c = np.where(((f1 < .0060) & (e > .07))[:, None], lin(trim), c)
        c = c * (.86 + .16 * g + .22 * (big - .5))[:, None]; return np.clip(c, .004, .85), g * .0004, np.full(len(P), .78, F32)
    return f


def yelek(hz, k, color='#1a181b', silver='#c9c9c4', hem=-.02):
    """Short black waistcoat with silver braid and a watch chain."""
    c0 = lin(color)
    def f(Q, X, N):
        q = W.Cut(Q, hz, k); c = np.tile(c0, (q.n, 1)); y2 = np.abs(q.y); edge = y2 - .36 * np.clip(q.z - .25, 0, 1); br = q.front * np.maximum(W.line(edge, .020, .0040), W.line(edge, .031, .0022)); br = np.maximum(br, W.line(q.z, hem + .022, .0036)); curl = q.front * (np.abs(np.hypot(y2 - .098, q.z - .275) - .020) < .0030) * 1.0; pk = q.front * (y2 > .062) * (y2 < .128) * W.line(q.z, .098, .0034); c = W.L(c, lin(silver), .92 * np.maximum(np.maximum(br, curl), pk)); chain = q.front * (np.abs(q.z - .150 - .9 * (y2 - .055) ** 2 * 10) < .0036) * (y2 < .10) * (np.sin(q.y * 900) > -.4); c = W.L(c, lin('#e6e3d8'), chain * 1.0); return W.finish(q, c, .0012 * (br + pk + curl + chain), .85, .18)
    return f


W.pestamal, W.velvet, W.yelek = pestamal, velvet, yelek


# ------------------------------------------------------------------------------------------------ heads: the black kukula of the horon dancers, wound round the head with hanging ends
class FolkHead(Head):
    def hatf(h, P):
        if h.f.hat != 'kukula': return Head.hatf(h, P)
        sk = h.skull(P); x, y, z = P.T; az = np.arctan2(y, x); low = .158 - .20 * np.minimum(.06, .06 - x).clip(-.2, .06) * .0 - .05 * step(.05, -.08, x); band = np.exp(-((z - low - .024) / .020) ** 2); d = sk - .010 - .004 * step(.20, .25, z) - .014 * band - .0024 * np.sin(z * 260 + az * 2.2) * step(low + .062, low + .03, z); d = smax(d, low - z, .006); s = 1.0
        l0 = .142; q = np.array(P, F32); kn = ellipsoid(q, (-.030, .096, l0 + .022), (.022, .016, .018)); t1 = Sweep([(-.030, .100, l0 + .020), (-.036, .118, l0 - .020), (-.040, .122, l0 - .085), (-.050, .118, l0 - .150)], V(1, 0, 0), [(.012, .012, .008, .008, 2), (.022, .022, .006, .006, 2), (.028, .028, .005, .005, 2), (.030, .030, .004, .004, 2)], 20); t2 = Sweep([(-.030, .098, l0 + .022), (-.062, .108, l0 - .006), (-.088, .106, l0 - .060), (-.100, .096, l0 - .115)], V(1, 0, 0), [(.011, .011, .008, .008, 2), (.018, .018, .006, .006, 2), (.024, .024, .005, .005, 2), (.026, .026, .004, .004, 2)], 20); return smin(d, smin(kn, np.minimum(t1(q), t2(q)), .006), .006)
    def hat_colour(h, P):
        if h.f.hat != 'kukula': return Head.hat_colour(h, P)
        P = AR(P); n = fbm(P, 40, 3, .6, 2); c = np.tile(lin(h.f.hatc[0]), (len(P), 1)) * (.8 + .5 * n)[:, None]; return np.clip(c, .003, .85), n * .0008, np.full(len(P), .85, F32)


KP.Head = FolkHead


# ------------------------------------------------------------------------------------------------ aiming hands
def reach(d, S, target, palm=(.085, 0, -.020), it=7):
    """Moves the wrist of arm S so that the palm comes to the target (body axes of the person, metres)."""
    A = d['pose']['arm' + S]; A['world'] = True; f = V(1, 1 if S == 'L' else -1, 1); tgt = np.asarray(target, float)
    for _ in range(it): g = K.Figure(d['build'], d['pose']); J, _ = g.at(1); X, Y, Z = g.grip[S]; cur = J['hand' + S] + (X * palm[0] + Y * palm[1] + Z * palm[2]) * g.s; A['to'] = tuple(np.array(A['to'], float) + (tgt - cur) / g.s * f * .9)
    return float(np.linalg.norm(tgt - cur))


class Folk(KP.Person):
    def add(s, name, V_, *a, **k): KP.Person.add(s, name, V_, *a, **k); s.parts[-1].body = np.asarray(V_, float)      # the points in the axes of the body, too
    # ---- clothes that are solids
    def prop_sash(s, color='#8f2327', lines='#e3c27a', z0=.000, z1=.142, ease=.047, tris=84):
        """Broad woven sash round the waist."""
        J, R = s.J['hips'], s.M['hips'][:3, :3]; k = s.k; o = J; a = R @ V(0, 0, 1); c0, c1 = lin(color), lin(lines)
        def f(P): d = s.fl.trunk(P) - ease * k; h = (P - o) @ a / k; w = .0035 * np.sin(h * 300 + 3 * P[:, 1]); return smax(np.abs(d + w * k) - .010 * k, (np.abs(h - (z0 + z1) / 2) - (z1 - z0) / 2) * k, .005)
        def col(Q, X, N): P = AR(Q); h = (P - o) @ a / k; g = fbm(P, 90, 2, .5, 3); u = (h + .02 * np.sin(P[:, 1] * 14)) % .030; c = np.where((u < .006)[:, None], c1, np.where(((u > .015) & (u < .018))[:, None], lin('#17130f'), c0)); return np.clip(c * (.85 + .3 * g)[:, None], .004, .85), g * .0005, np.full(len(P), .85, F32)
        c = J + a * .09 * k; s.solid('sash', f, c - V(.26, .28, .17), c + V(.26, .28, .17), col, tris, h=.006, dens=1.0)
    def prop_boots(s, color='#1c1d1f', top=.34, ease=.016, rim='#3a3b3d'):
        """Rubber boots; the trousers disappear in them."""
        k = s.k; c0, cr = lin(color), lin(rim); leg = {S: (s.J['shin' + S], s.J['foot' + S]) for S in 'LR'}; off = lambda P, S: np.linalg.norm(P - leg[S][0] - np.clip((P - leg[S][0]) @ (leg[S][1] - leg[S][0]) / ((leg[S][1] - leg[S][0]) @ (leg[S][1] - leg[S][0])), -.3, 1.3)[:, None] * (leg[S][1] - leg[S][0]), axis=1)
        for p in [p for p in s.parts if p.name == 'trousers']:                    # wide trousers end at the rim of the boots, whatever the cloth did below it
            V = p.body.copy(); left = off(V, 'L') < off(V, 'R'); low = np.zeros(len(V), bool)
            for S in 'LR': a, b = leg[S]; u = nrm(b - a); q = (b - V) @ u / k + .085; m = (left == (S == 'L')) & (q < top - .014); low |= m; V[m] -= u * ((top - .014 - q[m]) * k)[:, None]
            T = p.T[~low[p.T].all(1)]; i, t = np.unique(T, return_inverse=True); p.body, p.T, p.V = V[i], t.reshape(-1, 3), s.world(V[i]); p.Q = {n: v[i] for n, v in p.Q.items()}; p.keep = None if p.keep is None else np.asarray(p.keep)[i]; p.move = None if p.move is None else np.asarray(p.move)[i]
        for S in 'LR':
            a, b = leg[S]; u = nrm(b - a); L = np.linalg.norm(b - a); h = lambda P: (b - P) @ u / k + .085
            def f(P): d = s.fl.leg(P, S); q = h(P); d = d - (ease + .016 * step(.18, .34, q) + .004 * step(.020, .010, np.abs(q - top + .012))) * k; return smax(smax(d, (q - top) * k, .004), (.06 - q) * k, .004)
            def col(Q, X, N): P = AR(Q); q = h(P); g = fbm(P, 30, 3, .55, 3); mud = step(.20, .09, q + .10 * (g - .5)); c = np.where((q > top - .024)[:, None], cr, c0); c = mixc(c, lin('#4d4133'), .55 * mud); return c * (.8 + .4 * g)[:, None], g * .0005, np.where(mud > .5, .8, .32).astype(F32)
            A, T = mesh(f, np.minimum(a, b) - .16, np.maximum(a, b) + .16, .006); A, T = K.components(A, T); s.add('boot', A, T, A, col, 60, dens=.8)
    # ---- basket on the back
    def chestf(s, P): R = s.M['chest'][:3, :3]; return s.J['chest'] + (np.asarray(P, float) * s.k) @ R.T
    def onskin(s, P, ease=.050):
        P = np.array(P, float)
        for _ in range(8):
            e = .004; d = s.fl.upper(AR(P)); g = np.stack([s.fl.upper(AR(P + V(*(e * (np.arange(3) == i))))) - d for i in range(3)], 1); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9; P = P + g * (ease - d)[:, None] * .8
        return P
    def prop_basket(s, h=.50, r0=.135, r1=.220, tilt=3, heap=.13, straw='#b98d4e'):
        """Conical wicker basket (sepet) full of fresh tea leaves, with two woven straps."""
        k = s.k; R0 = s.M['spine1'][:3, :3]; a0, a1 = s.onskin(np.stack([s.J['spine1'] + R0 @ V(-.13, 0, .02) * k, s.chestf([(-.14, 0, .12)])[0]]), .030); up = nrm(a1 - a0); left = nrm(s.M['chest'][:3, 1] - up * s.M['chest'][:3, 1].dot(up)); n = np.cross(left, up); FL = .78; fi = math.atan((r1 - r0) * FL / h) + math.radians(tilt)
        n = n if n.dot(s.M['chest'][:3, 0]) < 0 else -n; ez = up * math.cos(fi) + n * math.sin(fi); ex = up * math.sin(fi) - n * math.cos(fi); R = np.stack([ex, np.cross(ez, ex), ez], 1); lo = a0 - ex * (r0 * FL + .004) * k + up * .02 * k; loc = lambda P: (AR(P) - AR(lo)) @ R.astype(F32) / k; st, st2 = lin(straw), lin('#7a5327'); H = h
        rad = lambda z: r0 + (r1 - r0) * np.clip(z / H, 0, 1.05) ** .85
        out = lambda q: np.hypot(q[:, 0] / np.where(q[:, 0] > 0, FL, .94), q[:, 1])      # the side on the back is flatter
        def f(P): q = loc(P); z = q[:, 2]; r = out(q); rr = rad(z); d = smax(r - rr, np.abs(z - H / 2) - H / 2, .012); d = smin(d, np.hypot(r - rad(H) - .004, z - H) - .013, .006); return smax(d, -smax(r - rr + .022, H - .055 - z, .006), .004) * k
        def col(Q, X, N):
            q = AR(Q); a = np.arctan2(q[:, 1], q[:, 0]); z = q[:, 2]; r = rad(z); n = 26; row = np.floor(z / .0165); ph = a * n / 2 / math.pi + .5 * (row % 2); st_ = np.abs(ph % 1 - .5) * 2; b = np.abs(z / .0165 % 1 - .5) * 2; g = fbm(q, 24, 3, .55, 3); id_ = np.sin(row * 12.9898 + np.floor(ph) * 78.233) * 43758.5453; id_ = id_ - np.floor(id_); up = np.sqrt(np.clip(1 - st_ ** 2, 0, 1)); c = mixc(np.tile(st, (len(q), 1)), st2, .55 * (1 - up) + .35 * step(.7, 1, b)) * (.72 + .45 * id_ + .25 * (g - .5))[:, None]; rim = z > H - .016; tw = np.sin(a * 60 + z * 160) * .5 + .5; c = np.where(rim[:, None], st * (.65 + .5 * tw)[:, None], c); bnd = np.abs(z - H * .52) < .014; c = np.where(bnd[:, None], lin('#6f4a22') * (.8 + .4 * tw)[:, None], c); return np.clip(c, .004, .8), (.0030 * up - .0022 * step(.7, 1, b)) * ~rim + .002 * tw * rim, np.full(len(q), .74, F32)
        c = lo + R @ V(0, 0, H / 2) * k; e = .42; A, T = mesh(f, c - e, c + e, .0075); A, T = K.components(A, T); s.add('basket', A, T, loc(A), col, 150, dens=.85)
        up = nrm(R.T @ V(0, 0, 1) * .45 + V(0, 0, 1)); top = V(0, 0, H - .050)
        def lump(q): f1, _, r, _ = cells(AR(q * [1, 1, 1.0]), .040, .9, 5); return f1, r
        def g_(P): q = loc(P); w = q - AR(top); t = w @ AR(up); r = np.linalg.norm(w - t[:, None] * AR(up), axis=1); d = np.hypot(np.maximum(r, 0), np.maximum(t, 0) * (r1 * .96) / (heap + .055)) - r1 * .96; d = smax(d, -t - .012, .01); d = smax(d, np.where(q[:, 2] < H + .004, out(q) - rad(q[:, 2]) + .032, -.05).astype(F32), .008); f1, _ = lump(q); return (d + .010 * (np.clip(f1 / .024, 0, 1.3) - .6) + .018 * (fbm(AR(q), 9, 2, .5, 8) - .5)) * k
        A, T = mesh(g_, c - .5, c + .55, .0072); A, T = K.components(A, T); s.add('leaves', A, T, loc(A), leafheap, 110, dens=1.0)
        for m in (1, -1):
            wall = lambda a, z: lo + R @ V((rad(z) - .004) * math.cos(a) * FL, m * (rad(z) - .004) * math.sin(a), z) * k; P = s.onskin(s.chestf([(-.10, .100 * m, .215), (-.02, .112 * m, .215), (.06, .118 * m, .165), (.115, .124 * m, .080), (.105, .150 * m, -.02), (.02, .178 * m, -.09), (-.10, .150 * m, -.120)])); P = np.concatenate([[wall(.75, H * .80)], P, [wall(1.05, H * .17)]]); P = np.stack([np.interp(np.linspace(0, len(P) - 1, 33), np.arange(len(P)), P[:, i]) for i in range(3)], 1); P[2:-2] = (P[:-4] + P[1:-3] + P[2:-2] + P[3:-1] + P[4:]) / 5; ps = AR(P); e0, e1 = AR(P[:7]), AR(P[-7:])
            def fs(Q): d, _ = KP_near(Q, ps); b = np.abs(s.fl.upper(AR(Q)) - .050 * k); return np.minimum(smax(d - .021 * k, b - .0060, .003), np.minimum(KP_near(Q, e0)[0], KP_near(Q, e1)[0]) - .0115 * k)
            def cs(Q, X, N): Q = AR(Q); d, t = KP_near(Q, ps); g = fbm(Q, 90, 2, .5, 3); w = np.abs(d) / .021; c = np.where((w > .62)[:, None], lin('#8e2a2a'), np.where((np.sin(t * 9) > .3)[:, None], lin('#e4d6b6'), lin('#25211d'))); return c * (.8 + .4 * g)[:, None], g * .0005, np.full(len(Q), .85, F32)
            s.solid('strap', fs, ps.min(0) - .04, ps.max(0) + .04, cs, 60, h=.0052, dens=.8)
    # ---- a handful of tea
    def prop_leaves(s, S='R', n=16, size=.045):
        c, X, Y, Z = s._hand_place(S, .105, -.030); r = np.random.default_rng(7); Vs, Ts, Q = [], [], []
        for i in range(n):
            d = nrm(X * .8 + V(0, 0, .35) + r.normal(0, .55, 3)); w = nrm(np.cross(d, r.normal(size=3))); u = np.cross(w, d); l = size * r.uniform(.75, 1.25); b = c + r.normal(0, .012, 3); o = len(Vs) * 6; p = [b, b + d * l * .45 + w * l * .22 + u * .004, b + d * l * .45 - w * l * .22 + u * .004, b + d * l]; Vs.append(np.array(p + [p[1] - u * .006, p[2] - u * .006])); Ts += [(o, o + 1, o + 2), (o + 2, o + 1, o + 3), (o, o + 5, o + 4), (o + 4, o + 5, o + 3)]
        A = np.concatenate(Vs); T = np.array(Ts); s.add('leaf', A, T, A, W.plain('#93bd3a', .5, .5), 4 * n, arm=(np.full(len(A), 1 if S == 'L' else -1), np.ones(len(A))), dens=1.0)
    # ---- kemençe and bow
    def prop_kemence(s, wood='#7a3b20', front='#c08a4e'):
        c, X, Y, Z = s._hand_place('L', .080, -.030); a = nrm(V(-.10, .20, 1.0)); fr = nrm(V(1, -.10, .10) - a * V(1, -.10, .10).dot(a)); sd = np.cross(a, fr); R = np.stack([fr, sd, a], 1); k = 1.0; loc = lambda P: (AR(P) - AR(c)) @ R.astype(F32); w0, w1 = lin(wood), lin(front)
        z = np.array([-.455, -.445, -.40, -.30, -.18, -.09, -.055, -.03]); sw = Sweep(np.stack([0 * z, 0 * z, z], 1), V(1, 0, 0), [(.010, .014, .020, .020, 3), (.016, .024, .034, .034, 3), (.019, .030, .041, .041, 3), (.019, .030, .043, .043, 3), (.018, .028, .039, .039, 3), (.017, .025, .031, .031, 3), (.014, .018, .020, .020, 3), (.011, .013, .013, .013, 3)], 50); hd = lambda q: smax(ellipsoid(q, (.0, 0, .105), (.05, .034, .046)), np.abs(q[:, 0] + .004) - .011, .003)
        def f(P): q = loc(P); d = smin(sw(q), box(q, V(0, 0, .02), V(.010, .012, .075), .004), .010); d = smin(d, hd(q), .008); d = np.minimum(d, box(q, V(.022, 0, -.235), V(.009, .018, .0035), .001)); return np.minimum(d, np.minimum(np.minimum(capsule(q, (.0, -.022, .120), (.034, -.022, .120), .0045), capsule(q, (0, .022, .120), (.034, .022, .120), .0045)), capsule(q, (0, 0, .095), (.034, 0, .095), .0045)))
        def col(Q, X_, N): q = AR(Q); x, y, z = q.T; g = fbm(np.stack([x * 60, y * 160, z * 12], 1).astype(F32), 1, 3, .55, 3); face = (x > .012) & (z < -.05); c = np.where(face[:, None], w1, w0) * (.65 + .7 * g)[:, None]; hole = face & (np.abs(np.hypot((np.abs(y) - .020) * 2.2, (z + .235)) - .030) < .0042); c = np.where((hole | (face & (np.abs(np.abs(y) - .034) < .0018) & (z > -.43)))[:, None], .012, c); st = (np.abs(np.abs(y) - .0072) < .0011) | (np.abs(y) < .0011); st = st & (x > .008) & (z > -.42) & (z < .09); c = np.where(st[:, None], lin('#d9d6cc'), c); fb = (x > .006) & (z > -.10) & (z < .078) & ~st; c = np.where(fb[:, None], lin('#241813'), c); return np.clip(c, .004, .8), 0 * x, np.full(len(q), .34, F32)
        A, T = mesh(f, c - .5, c + .22, .0052); A, T = K.components(A, T); s.add('kemence', A, T, loc(A), col, 170, dens=1.5)
        b, X, Y, Z = s._hand_place('R', .080, -.026); aim = c + R @ V(.034, 0, -.165); u = nrm(aim - b); e = nrm(fr - u * fr.dot(u)); p0, p1 = b - u * .09, b + u * .50; P = np.stack([p0 + (p1 - p0) * t + e * (.026 * math.sin(math.pi * t) + .006) for t in np.linspace(0, 1, 12)]); ps = AR(P); hair = lambda Q: box(Q, (p0 + p1) / 2 - e * .004, V(.29, .0035, .0010), .0006, np.stack([u, np.cross(e, u), e], 1)); f = lambda Q: np.minimum(KP_near(Q, ps)[0] - .0052, hair(Q))
        s.bow_hit = float(np.linalg.norm(np.cross(aim - b, u))); s.solid('bow', f, np.minimum(p0, p1) - .06, np.maximum(p0, p1) + .06, lambda Q, X, N: (np.where((hair(AR(Q)) < .0012)[:, None], lin('#e6dcc4'), lin('#5b2f1a')), np.zeros(len(Q), F32), np.full(len(Q), .5, F32)), 40, 'R', h=.0042, dens=.9)


def KP_near(P, pts): from rider_a_sdf import nearest_on_polyline; return nearest_on_polyline(AR(P), AR(pts), False)


def leafheap(Q, X, N):
    """A heap of plucked tea: two leaves and a bud, thousands of times."""
    q = AR(Q); w = q + (np.stack([fbm(q, 30, 2, .5, s) for s in (1, 2, 3)], 1) - .5) * .03; f1, f2, r, _ = cells(AR(w * [1, .62, 1]), .024, .95, 5); g1, g2, r2, _ = cells(AR(w[:, [1, 0, 2]] * [1, .60, 1] + .3), .020, .95, 9); top = r2 > .45; f1, f2, r = np.where(top, g1, f1), np.where(top, g2, f2), np.where(top, (r2 - .45) / .55, r); e = np.clip((f2 - f1) / .009, 0, 1); a, b, y = lin('#8cbb3a'), lin('#578a2d'), lin('#cfe070'); c = np.where((r < .42)[:, None], a, np.where((r < .72)[:, None], b, y)) * (.70 + .55 * ((r * 7.13) % 1))[:, None]; c = c * (.30 + .70 * e ** .7)[:, None]; return np.clip(c, .004, .8), .0035 * e, np.full(len(q), .60, F32)


# ------------------------------------------------------------------------------------------------ who they are
RUBBER = dict(kind='leather', a='#1c1d1f', b='#1c1d1f', sole='#101112'); HIGHB = dict(kind='leather', a='#16120f', b='#16120f', sole='#0e0c0b', boot=1); SLIPPER = dict(kind='leather', a='#2a1a14', b='#2a1a14', sole='#15100c')
def salvar(color='#3c3a55', kind='floral', b='#c98aa0', tris=230): return dict(kind='trousers', cut=dict(ease=.030, leg=((0, .112), (.5, .110), (1, .092), (1.18, .078), (1.32, .058), (1.55, .054)), cuff=1.36), col=('skirt', dict(color=color, kind=kind, b=b, length=-3)), tris=tris, long=1.05, around=1.05, soft=6e-6, pins='waist', dens=.8)
def zipka(color='#1b191c', tris=230): return dict(kind='trousers', cut=dict(ease=.034, leg=((0, .116), (.5, .108), (1, .082), (1.35, .060), (2, .051)), cuff=2.02), col=('trousers', dict(color=color)), tris=tris, long=1.05, around=1.04, soft=8e-6, pins='waist', dens=.75)
def apron(length=-.50, tris=190, wide=1.0, **k): return dict(kind='skirt', cut=dict(length=length, waist=.115, ease=.030, flare=((.13, .125), (0, .195), (-.3, .215 * wide), (-.80, .235 * wide))), col=('pestamal', dict(length=length, **k)), tris=tris, long=1.0, around=lambda p: 1.0 + .12 * step(.05, .55, p.s), bend=6e-6, soft=5e-6, pins='waist', settle=800, dens=1.0)
def gown(color, trim='#d8b04a', flowers='', length=-.74, wide=1.12, tris=250): return dict(kind='skirt', cut=dict(length=length, flare=((.13, .105), (0, .180), (-.3, .225 * wide), (-.80, .270 * wide))), col=('velvet', dict(color=color, trim=trim, hem=length, flowers=flowers)), tris=tris, long=1.0, around=lambda p: 1.0 + .34 * step(.05, .55, p.s), bend=2e-6, soft=2e-6, pins='waist', settle=900, dens=.85)
def vest(tris=210): return dict(kind='top', cut=dict(ease=.030, hem_=.075, neck=(.50, .30, .094, .090), no_sleeves=True, body=((-.2, .118, .128, .178), (0, .118, .124, .172), (.1, .122, .112, .165), (.3, .132, .12, .172), (.45, .1, .1, .15)), open_=lambda z: .012 + .36 * (z - .25).clip(0)), col=('yelek', dict(hem=.075)), tris=tris, long=1.0, around=1.0, bend=1.2e-5, soft=1.2e-5, pins='neck=900,.12,.42 all=260')

PICK = lambda y=.10, z=-.45, x=.35: dict(to=(x, y, z), pole=(-.5, 1, -.2), x=(.55, -.20, -.80), z=(.70, .55, .45), rest=38)
BEND = dict(hips=(-.10, .012, .050, 4, 30, 2), footL=(-.02, .150, 12), footR=(.10, .165, 20))
def picker_a(): d = dict(build=Build(height=1.62, **{**WOMAN, 'waist': 1.02, 'chest': 1.0, 'hip': 1.08, 'neck': .95}, fat=.35, stoop=6), face=Face(woman=1, age=.6, skin='#cd9c7c', hair='#5a4636', style='none', hat='scarf', hatc=('#efe7d3', '#c8323a', '#e08a2f', '#2f6f8f'), full=1, open=.12, smile=.7, seed=61), hop=0, sway=.05, fingers=dict(L='relax', R='hold'), pose=dict(BEND, spine=(11, 0, 6), head=(-16, 6, 3), armL=PICK(.06), armR=PICK(.10)), wear=[salvar(), pullover('#b8433a', 'rib', slim=1, tris=360), apron()], shoes=RUBBER, props=[('boots',), ('basket',), ('leaves', 'R')]); print('hands', reach(d, 'L', (.47, .115, .800)), reach(d, 'R', (.44, -.125, .815))); return d
def picker_b(): d = dict(build=Build(height=1.66, **WOMAN), face=Face(woman=1, age=.2, skin='#d3a180', hair='#3a2418', style='none', hat='scarf', hatc=('#f0b93a', '#c8323a', '#f6eedb', '#2f7f5f'), smile=1, open=.6, seed=63), hop=.05, sway=.05, fingers=dict(L='relax', R='open'), pose=dict(hips=(-.06, .022, .030, 12, 15, 3), footL=(.03, .13, 10), footR=(-.05, .16, 22), spine=(5, -3, 4), head=(-14, -8, -4), armL=PICK(.06), armR=dict(to=(.16, .22, .36), pole=(-.1, 1, -.6), x=(.1, .30, 1), z=(-1, .1, .1), wave=1.0)), wear=[salvar('#2f4a3c', 'floral', '#e0b24a'), pullover('#e2d6bc', 'cable', slim=1, raised=True, tris=360), apron(stripes=((.000, '#1d2c4a'), (.050, '#e9dfc9'), (.062, '#b8352b'), (.092, '#e9dfc9'), (.100, '#1d2c4a'), (.132, '#e2a63a'), (.140, '#1d2c4a')), band='#1d2c4a')], shoes=RUBBER, props=[('boots',), ('basket',)]); print('hand', reach(d, 'L', (.41, .17, .835))); return d

STEP = dict(hips=(.0, .012, .040, 0, 3, 1), footL=(-.05, .110, 8), footR=(.17, .095, 6, 16))
def dancer(i, woman, **k):
    r = np.random.default_rng(80 + i); arm = dict(to=(.10, .22, .30), pole=(-.1, 1, -.6), x=(.1, .45, 1), z=(-.9, -.2, .2), wave=.45, rest=70); p = dict(STEP, spine=(-3, 0, 0), head=(-4, 0, 0), armL=dict(arm), armR=dict(arm), rest=70)
    if woman: d = dict(build=Build(height=k.get('height', 1.67), **WOMAN), face=Face(woman=1, skin=k['skin'], hair='#33201a', style='none', hat='scarf', hatc=k['scarf'], smile=1, open=.35, seed=90 + i), wear=[gown(k['dress'], flowers=k.get('flowers', '')), dict(tee(k['dress'], kind='plain', slim=1, cuff=1.97, hem=.02, tris=250), col=('velvet', dict(color=k['dress'], hem=-3, flowers=k.get('flowers', '')))), apron(-.46, 150)], shoes=SLIPPER, shins='#e6dcc6')
    else: d = dict(build=Build(height=k.get('height', 1.78), muscle=.9), face=Face(skin=k['skin'], hair='#1b1310', style='short', beard=k.get('beard', .4), moust=k.get('moust', 0), hat='kukula', hatc=('#171518', '#171518'), smile=.9, open=k.get('open', .5), seed=90 + i), wear=[zipka(), shirt('#e9e6dc', '#e9e6dc', kind='plain', hem=.075, tris=290, raised=True), vest()], shoes=HIGHB, props=[('sash',)])
    return dict(d, pose=p, hop=1.0, sway=0.0, fingers=dict(L='hold', R='hold'))


def horon(gap=.80):
    who = [dict(woman=0, skin='#c6926c', beard=.8, height=1.77), dict(woman=1, skin='#d7a888', dress='#8c1f33', scarf=('#f1e6cc', '#c8323a', '#e2a63a', '#2f6f8f')), dict(woman=0, skin='#b98560', beard=.2, moust=1, height=1.81, open=.8), dict(woman=1, skin='#dcb090', dress='#1f5a4a', flowers='#e6d9b4', scarf=('#e8a93a', '#a5262a', '#f3ead6', '#2f6b57')), dict(woman=0, skin='#c99a74', beard=.5, height=1.75, open=.35)]; ps = []; n = len(who); xs = [(i - (n - 1) / 2) * gap for i in range(n)]; at = [(x, .10 * (x / 1.6) ** 2 * 1.6) for x in xs]; yaw = [-9 * (x / 1.6) for x in xs]; ds = []
    for i, w in enumerate(who): ds.append(dancer(i, **{k: v for k, v in w.items()}))
    for i, d in enumerate(ds):                                                    # both hands of neighbours meet at one point
        for S, m in (('L', 1), ('R', -1)):
            j = i + m; a = math.radians(yaw[i]); Rz = rot_axis(V(0, 0, 1), a)
            if 0 <= j < n: w = V((at[i][0] + at[j][0]) / 2, (at[i][1] + at[j][1]) / 2 - .08, 1.80 - .03 * abs(i - 2))
            else: w = V(at[i][0] + .40 * m, at[i][1] - .10, 1.84)
            q = (w - V(*at[i], 0)) @ Rz; e = reach(d, S, (-q[1] - (.012 if S == 'L' else -.012), q[0], q[2]), palm=(.07, 0, -.018)); print(f'horon {i}{S}: {e * 1000:.0f} mm', flush=True) if e > .02 else None
    return [Folk(d, seed=11 + i, at=at[i], yaw=yaw[i]) for i, d in enumerate(ds)]


def kemenceci():
    d = dict(build=Build(height=1.75, muscle=.8, fat=.3, stoop=3), face=Face(skin='#bd8863', hair='#5d564c', style='short', beard=.35, moust=1, age=.6, hat='kukula', hatc=('#171518', '#171518'), smile=1, open=.55, nose=1.12, seed=71), hop=.25, sway=.06, fingers=dict(L='hold', R='hold'), pose=dict(hips=(0, .03, .020, 8, 2, 3), footL=(.02, .12, 10), footR=(.12, .16, 22), spine=(2, 3, -4), head=(4, 8, 5), armL=dict(to=(.28, -.02, -.10), pole=(-.2, 1, -1), x=(.55, -.60, .55), z=(.45, .90, .20), rest=40), armR=dict(to=(.30, -.04, -.32), pole=(-.4, 1, -.4), x=(.60, -.75, .0), z=(.60, .45, .65), wave=.45, rest=40)), wear=[zipka('#23201f'), shirt('#dfe3e2', '#6f8fa3', kind='stripe', size=.026, hem=.075, tris=290), vest()], shoes=HIGHB, props=[('sash', '#6d1a2a', '#e0c890'), ('kemence',)]); print('hands', reach(d, 'L', (.33, .135, 1.33), palm=(.08, 0, -.03)), reach(d, 'R', (.40, -.165, 1.085), palm=(.08, 0, -.026))); return d


def tight(m, most=8, area=12e-4):
    """Closes the thin cracks that stay where the light mesh lost slivers nobody had seen: small open loops inside one part get their triangles back."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    pr = m.rnd.astype(int); new, own = [], []
    for p in np.unique(pr):
        k = np.nonzero(pr == p)[0]; w = m.w[k]; at = dict(zip(w.ravel().tolist(), m.tri[k].ravel().tolist())); E = {(int(a), int(b)) for t in w for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}; nx = {}; n = int(w.max()) + 1; e = np.array(list(E)); _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False); many = np.bincount(lab[w[:, 0]], minlength=lab.max() + 1)
        for a, b in E:
            if (b, a) not in E: nx.setdefault(b, []).append(a)
        done = set()
        for s0 in nx:
            if s0 in done or many[lab[s0]] < 12: continue
            way = [s0]
            while len(way) <= most:
                q = [v for v in nx.get(way[-1], []) if v == s0 and len(way) > 2 or v not in way]
                if not q or q[0] == s0 or s0 in q: break
                way.append(q[0])
            if not (3 <= len(way) <= most and s0 in nx.get(way[-1], [])) or done & set(way): continue
            P = m.V[[at[v] for v in way]]; j = min(range(len(way)), key=lambda i: max(np.linalg.norm(P - P[i], axis=1))); way = way[j:] + way[:j]; P = m.V[[at[v] for v in way]]; c = np.cross(P[1:-1] - P[0], P[2:] - P[0]); L = np.linalg.norm(c, axis=1)
            if L.sum() / 2 > area: continue
            done |= set(way); q = [i for i in range(len(L)) if L[i] > 1e-9]; new += [((at[way[0]], at[way[i + 1]], at[way[i + 2]]), c[i] / L[i], L[i] / 2) for i in q]; own += [p] * len(q)
    if not new: return m
    k = np.array([np.nonzero(pr == p)[0][0] for p in own])
    for q in ('uv', 'poly', 'mat', 'rnd', 'smooth'): v = getattr(m, q); setattr(m, q, np.concatenate([v, v[k]]))
    m.tri = np.concatenate([m.tri, [t for t, _, _ in new]]); m.fn = np.concatenate([m.fn, [f for _, f, _ in new]]); m.area = np.concatenate([m.area, [a for _, _, a in new]]); m.vis = np.concatenate([m.vis, np.full(len(new), .02)]); m.weld(); print(m.name, len(new), 'triangles close cracks', flush=True); return m


def people(names, draft):
    import time
    ms = []; t = time.time()
    def say(m): m = tight(m); print(f'{m.name}: {len(m.tri)} tris, {time.time() - t:.0f} s', flush=True); ms.append(m)
    for n in names:
        if n == 'horon_row': P = [q for p in horon() for q in p.parts]; say(KB.person_mesh(n, P, 1160 * 5, dict(kind='crowd', pose='horon', people=5)))
        else: p = Folk(dict(tea_picker_a=picker_a, tea_picker_b=picker_b, kemence_player=kemenceci)[n](), seed=9); say(KB.person_mesh(n, p.parts, dict(tea_picker_a=1750, tea_picker_b=1750).get(n, 1700), dict(kind='crowd', pose=dict(tea_picker_b='wave', kemence_player='music').get(n, 'work'), people=1)))
    return ms


def bake_life(key, names, look, w, h, sun, sky, draft):
    ms = people(names, draft) if key == 'people' else [ANIMALS[n]() for n in names]
    out, _ = KB.bake_people(ms, look, w, h, n_sun=4 if draft else 9, n_sky=12 if draft else 28); return out


# ------------------------------------------------------------------------------------------------ animals (body axes: X forward, Y left, Z up; in the kit they look towards −x, their left side to the trail)
def turned(P): P = np.asarray(P, float); return P * [-1, -1, 1]


class Beast:
    """Distance fields and fur of one animal → Parts."""
    def __init__(s): s.parts = []
    def add(s, name, f, lo, hi, col, tris, h=.009, keep=None, biggest=1, dens=1.0, soft=0.0, slack=1.0):
        A, T = mesh(f, V(*lo), V(*hi), h, slack=slack) if slack != 1.0 else mesh(f, V(*lo), V(*hi), h)
        if biggest: A, T = K.components(A, T, biggest)
        s.parts.append(Part(name, turned(A), T, A, col, tris, None if keep is None else keep(A), None, dens=dens, soft=soft)); return A, T
    @staticmethod
    def fold(P): q = np.array(P, F32); q[:, 1] = np.abs(q[:, 1]); return q
    @staticmethod
    def legs(q, L, R): d = capsule(q, L[0], L[1], R[0], R[1]); return d
    def mesh(s, name, tris, **x): return tight(KB.person_mesh(name, s.parts, tris, dict(kind='animal', **x)))


def warp_yaw(P, piv, a, x0, x1):
    """Turns the neck and head to the side: points in front of x0 turn by up to a degrees round the pivot."""
    t = step(x0, x1, P[:, 0]) * math.radians(-a); c, sn = np.cos(t), np.sin(t); x, y = P[:, 0] - piv[0], P[:, 1] - piv[1]; return np.stack([piv[0] + c * x - sn * y, piv[1] + sn * x + c * y, P[:, 2]], 1).astype(F32)


class Cow(Beast):
    """Small fawn cow of the coast: dark legs and face, pale ring round the muzzle, collar with blue beads and a brass bell."""
    YAW, PITCH, HEAD, HS = 26.0, 34.0, V(1.040, 0, 1.185), 1.17
    def __init__(s): Beast.__init__(s); s.R = rot_axis(V(0, 1, 0), math.radians(s.PITCH)); s.build()
    def wp(s, P): return warp_yaw(P, (.58, 0), s.YAW, .50, .98)
    def loc(s, P): return AR((np.asarray(P, float) - s.HEAD) @ s.R / s.HS)                    # P already straightened
    LEG = dict(F=[((.440, .150, .820), .125), ((.375, .158, .620), .090), ((.420, .146, .365), .0570), ((.405, .142, .135), .0410), ((.425, .144, .075), .0470)], B=[((-.560, .130, .850), .185), ((-.440, .172, .640), .125), ((-.690, .146, .430), .0580), ((-.655, .142, .140), .0420), ((-.632, .144, .075), .0480)])
    def body(s, P):
        q = s.fold(P); x, y, z = q.T
        t = Sweep([(-.835, 0, 1.000), (-.780, 0, 1.000), (-.640, 0, .985), (-.450, 0, .945), (-.150, 0, .890), (.150, 0, .880), (.380, 0, .905), (.560, 0, .930), (.700, 0, .950), (.770, 0, .960)], V(0, 0, 1), [(.05, .09, .06, .06, 2), (.135, .170, .135, .135, 2.2), (.210, .230, .215, .215, 2.3), (.255, .300, .265, .265, 2.3), (.285, .350, .325, .325, 2.2), (.300, .330, .305, .305, 2.2), (.310, .305, .235, .235, 2.2), (.255, .290, .190, .190, 2.1), (.170, .200, .135, .135, 2.0), (.06, .09, .06, .06, 2)], 60); d = t(P)
        d = smin(d, sphere(q, (-.500, .185, 1.120), .050), .11); d = smin(d, sphere(q, (-.765, .080, 1.075), .040), .08); d = smin(d, ellipsoid(q, (.430, .165, .930), (.145, .080, .230)), .06); d = smin(d, ellipsoid(q, (-.100, 0, 1.185), (.62, .022, .020)), .05)
        n = Sweep([(.430, 0, .985), (.620, 0, 1.030), (.800, 0, 1.085), (.960, 0, 1.140), (1.060, 0, 1.160)], V(0, 0, 1), [(.235, .285, .180, .180, 2.2), (.198, .262, .148, .148, 2.2), (.165, .212, .120, .120, 2.2), (.138, .160, .100, .100, 2.1), (.090, .100, .070, .070, 2)], 40); d = smin(d, n(P), .06); d = smin(d, ellipsoid(P, (.745, 0, .800), (.150, .016, .150), rot_axis(V(0, 1, 0), math.radians(-24))), .05)
        for k in 'FB':
            L = s.LEG[k]; off = np.where(P[:, 1] > 0, .045, -.050) * (1 if k == 'F' else -1); w = np.array(q); w[:, 0] = x - off * step(.80, .15, z); l = None
            for (a, ra), (b, rb) in zip(L[:-1], L[1:]): c = capsule(w, a, b, ra, rb); l = c if l is None else smin(l, c, .035 if ra > .06 else .018)
            a = V(*L[4][0]); hf = Sweep([a + V(-.004, 0, .010), a + V(.010, 0, -.030), a + V(.018, 0, -.074)], V(1, 0, 0), [(.040, .036, .040, .040, 2.4), (.050, .040, .047, .047, 2.6), (.062, .046, .054, .054, 2.8)], 14)(w); hf = smax(hf, .002 - z, .004); hf = smax(hf, -box(w, a + V(.06, 0, -.05), V(.05, .003, .05), .001), .003); l = smin(l, hf, .006); l = smin(l, sphere(w, V(*L[2][0]) + (V(-.040, 0, .025) if k == 'B' else V(.012, 0, 0)), .036 if k == 'B' else .044), .02); d = smin(d, l, .06 if k == 'B' else .05)
        ud = smin(ellipsoid(q, (-.420, 0, .565), (.165, .120, .105)), ellipsoid(q, (-.430, .060, .520), (.090, .055, .060)), .03)
        for tx in (-.50, -.375): ud = smin(ud, capsule(q, (tx, .058, .480), (tx, .062, .430), .0150, .0105), .012)
        d = smin(d, ud, .03); return d
    def tail(s, P): tl = Sweep([(-.790, 0, 1.130), (-.850, 0, 1.110), (-.878, .006, .980), (-.880, .012, .780), (-.872, .020, .580), (-.868, .024, .470), (-.866, .024, .350)], V(1, 0, 0), [(.040, .040, .036, .036, 2), (.030, .030, .028, .028, 2), (.021, .021, .020, .020, 2), (.017, .017, .016, .016, 2), (.017, .017, .017, .017, 2), (.038, .038, .036, .036, 2), (.006, .006, .006, .006, 2)], 40); return tl(P)
    def head(s, q):
        """Head space: x along the nose, z towards the forehead."""
        w = s.fold(q); x, y, z = w.T; d = Sweep([(-.060, 0, -.010), (.000, 0, .000), (.100, 0, .000), (.200, 0, -.008), (.300, 0, -.016), (.370, 0, -.020), (.420, 0, -.022), (.448, 0, -.022)], V(0, 0, 1), [(.050, .060, .060, .060, 2), (.088, .110, .098, .098, 2.3), (.078, .120, .104, .104, 2.5), (.060, .094, .078, .078, 2.5), (.050, .076, .062, .062, 2.4), (.046, .066, .064, .064, 2.4), (.040, .054, .062, .062, 2.4), (.018, .024, .030, .030, 2.2)], 40)(q)
        d = smin(d, ellipsoid(w, (.120, .080, .030), (.050, .026, .026)), .025); d = smax(d, -ellipsoid(w, (.150, .112, .020), (.026, .016, .016)), .012); d = smin(d, sphere(w, (.146, .0870, .018), .0235), .004); d = smin(d, ellipsoid(w, (.405, .034, .002), (.030, .024, .022)), .015); d = smax(d, -ellipsoid(w, (.436, .036, .010), (.016, .010, .0085), rot_axis(V(0, 0, 1), .5)), .006); d = smax(d, -box(w, V(.42, 0, -.052), V(.075, .09, .0022), .001), .006)
        ear = Sweep([(.000, .080, .030), (-.012, .130, .034), (-.020, .190, .026), (-.022, .238, .010), (-.018, .256, .000)], V(1, 0, -.35), [(.018, .018, .014, .014, 2), (.040, .034, .012, .012, 2.2), (.050, .042, .011, .011, 2.2), (.032, .028, .008, .008, 2.1), (.008, .008, .004, .004, 2)], 24)(w); ear = smax(ear, -ellipsoid(w, (.026, .180, .024), (.030, .062, .030)), .008); d = smin(d, ear, .014); tuft = ellipsoid(w, (.006, 0, .086), (.040, .044, .030)); return smin(d, tuft, .03)
    def horns(s, q): w = s.fold(q); return Sweep([(-.012, .056, .070), (-.018, .098, .098), (-.010, .140, .120), (.022, .162, .150), (.055, .160, .176)], V(1, 0, 0), [(.021, .021, .019, .019, 2), (.0195, .0195, .018, .018, 2), (.016, .016, .015, .015, 2), (.011, .011, .010, .010, 2), (.004, .004, .004, .004, 2)], 24)(w)
    def whole(s, P):
        p = s.wp(P); d = s.body(p); near = (p[:, 0] > .72) & (p[:, 2] > .60); h = np.full(len(P), 1., F32); h[near] = s.head(s.loc(p[near])) * s.HS; return smin(smin(d, h, .045), s.tail(P), .03)
    def build(s):
        lo, hi = (-.95, -.62, -.01), (1.55, .80, 1.50); s.add('head', s.whole, lo, hi, s.fur, 1500, .0110, lambda A: .5 + .5 * step(.70, .9, A[:, 0]) + .15 * step(.45, .3, A[:, 2]), dens=1.0)
        g = lambda P: (lambda p: np.where(p[:, 0] > .7, s.horns(s.loc(p)), 1.).astype(F32))(s.wp(P)); s.add('horn', g, (.7, -.3, 1.0), (1.45, .75, 1.55), lambda Q, X, N: (lambda q: (mixc(np.tile(lin('#d8c8a4'), (len(q), 1)), lin('#2c241d'), step(.125, .165, q[:, 2])) * (.8 + .3 * fbm(q, 60, 2, .5, 3))[:, None], np.zeros(len(q), F32), np.full(len(q), .4, F32)))(s.loc(s.wp(AR(Q)))), 60, .0052, biggest=2); s.collar()
    def collar(s):
        c, ax = V(.800, 0, 1.075), nrm(V(.86, 0, .32)); u = V(0, 1, 0); w = np.cross(ax, u); B = np.stack([ax, u, w], 1); L = np.linspace(0, 2 * math.pi, 73)[:-1]; line_ = np.linspace(.02, .4, 160)
        rad = np.array([line_[np.argmax(s.body(AR(c + (u * math.cos(a) + w * math.sin(a)) * line_[:, None])) > 0)] for a in L]); rad = np.convolve(np.r_[rad[-4:], rad, rad[:4]], np.ones(9) / 9, 'valid'); low = np.argmin([(u * math.cos(a) + w * math.sin(a))[2] for a in L]); bc = c + (u * math.cos(L[low]) + w * math.sin(L[low])) * (rad[low] + .070)
        def parts(P): p = s.wp(P); q = (p - c) @ B; a = np.arctan2(q[:, 2], q[:, 1]) % (2 * math.pi); r = np.hypot(q[:, 1], q[:, 2]); R = np.interp(a, np.r_[L, 2 * math.pi], np.r_[rad, rad[0]]) + .010; return p, q, a, r - R
        def strap(P): p, q, a, r = parts(P); return np.hypot(np.maximum(np.abs(q[:, 0]) - .022, 0), r) - .0075
        def cs(Q, X, N): p, q, a, r = parts(AR(Q)); g = fbm(p, 60, 3, .55, 3); bead = np.hypot((a * 26 / math.pi) % 1 - .5, q[:, 0] / .020 * .5); c_ = np.where((bead < .30)[:, None], np.where(((np.floor(a * 26 / math.pi)) % 3 == 0)[:, None], lin('#f2ead8'), lin('#1f6fb5')), lin('#6d3322')) * (.75 + .5 * g)[:, None]; return c_, .003 * (bead < .30), np.where(bead < .30, .25, .7).astype(F32)
        s.add('strap', strap, (.5, -.35, .70), (1.15, .65, 1.35), cs, 90, .0058)
        def bell(P): p = s.wp(P); q = p - AR(bc); t = np.clip((.055 - q[:, 2]) / .115, 0, 1); a, b = .028 + .030 * t ** .8, .022 + .024 * t ** .8; d = (np.hypot(q[:, 0] / a, q[:, 1] / b) - 1) * b; d = smax(d, np.abs(q[:, 2] + .0025) - .0575, .010); d = np.maximum(d, -np.maximum((np.hypot(q[:, 0] / (a - .006), q[:, 1] / (b - .006)) - 1) * b, q[:, 2] + .035)); return np.minimum(d, np.hypot(np.hypot(q[:, 0], q[:, 2] - .066) - .013, q[:, 1]) - .005)
        def cb(Q, X, N): p = s.wp(AR(Q)) - AR(bc); g = fbm(p, 40, 3, .6, 4); c_ = lin('#b98d3f') * (.6 + .7 * g)[:, None]; c_ = np.where((np.abs(p[:, 2] + .036) < .004)[:, None], c_ * .5, c_); return np.clip(c_, .004, .8), g * .001, np.full(len(p), .32, F32)
        s.add('bell', bell, (.55, -.2, .55), (1.1, .5, 1.05), cb, 70, .0052)
    def hair(s, P, a, b, seed=3):
        z = P[:, 2]; leg = step(.55, .40, z)[:, None]; f = AR(nrmr(np.stack([-np.ones(len(P)), 0 * z, -.35 + 0 * z], 1) * (1 - leg) + V(-.1, 0, -1) * leg)); n = fbm(P, 7, 2, .5, 11) - .5; u = (P * f).sum(1); return fbm(AR(P * a - f * (u * (a - b))[:, None] + (n * 2)[:, None]), 1.0, 3, .55, seed) - .5
    def fur(s, Q, X, N):
        P = AR(Q); p = s.wp(P); q = s.loc(p); w = s.fold(p); x, y, z = w.T; hq = s.fold(q); hx, hy, hz = hq.T; hd = (p[:, 0] > .86) & (s.head(q) < .02); big = fbm(P, 4, 3, .55, 5) - .5; st = s.hair(P, 170, 14); st2 = s.hair(P, 60, 8, 8); FAWN, DEEP, CREAM, PINK, DARK = (lin(c) for c in ('#9f6c40', '#5c3a25', '#e8d4b2', '#d9a590', '#2a2019'))
        c = np.tile(FAWN, (len(P), 1)); c = mixc(c, DEEP, .55 * step(.40, .85, x + .3 * big) * ~hd); c = mixc(c, DEEP, .35 * step(1.02, 1.20, z + .15 * big) * ~hd); c = mixc(c, CREAM, .80 * step(.68, .54, z + .10 * big) * step(.62, .30, np.abs(p[:, 0] + .10)) * ~hd); inner = step(-.10, .55, N[:, 1] * np.sign(P[:, 1]) + .5 * big) * step(.80, .62, z + .2 * big); c = mixc(c, DEEP * .75, .75 * step(.56, .32, z + .16 * big) * (1 - inner)); c = mixc(c, CREAM, .72 * inner); c = mixc(c, CREAM, .5 * step(.17, .12, z) * step(.09, .12, z)); ud = (np.hypot((p[:, 0] + .42) / .20, y / .14) < 1.0) & (z < .60) & (z > .40) & (p[:, 0] < -.24); c = np.where(ud[:, None], PINK, c); tl = (p[:, 0] < -.835) & (z < .56); c = np.where(tl[:, None], DARK * 1.3, c)
        hc = np.tile(FAWN * .85, (len(P), 1)); hc = mixc(hc, DEEP * .75, .85 * step(.05, .22, hx) * step(.40, .33, hx)); hc = mixc(hc, CREAM, .92 * step(.325, .355, hx + .012 * st2) * step(.43, .40, hx + .25 * np.maximum(hz, 0))); hc = mixc(hc, CREAM, .55 * np.exp(-((hx - .150) / .040) ** 2 - ((hy - .095) / .030) ** 2 - ((hz - .014) / .030) ** 2)); ear_in = (hy > .11) & (q[:, 0] > -.012) & (np.abs(hz - .02) < .06) & (hx < .06); hc = mixc(hc, CREAM * .9, .7 * ear_in); hc = mixc(hc, DEEP * .5, .8 * step(.205, .245, hy)); nose = (hx > .392) & (hz < .040) & (hz > -.050) | (hx > .43); hc = np.where(nose[:, None], lin('#2b2523'), hc); tf = (hx < .055) & (hz > .078); hc = np.where(tf[:, None], FAWN * 1.05, hc)
        e = np.stack([hx - .146, hy - .0870, hz - .018], 1); r = np.linalg.norm(e, axis=1); eye = (r < .0245) & (np.abs(e[:, 2] + .10 * e[:, 0]) < .0150) & (hy > .092) & hd; lid = (r < .0315) & (np.abs(e[:, 2] + .10 * e[:, 0]) < .0205) & (hy > .090) & hd & ~eye; hc = np.where(lid[:, None], DARK, hc); hc = np.where(eye[:, None], lin('#1d1410'), hc); hc = np.where((eye & (np.hypot(e[:, 0] + .003, e[:, 2] - .007) < .0040))[:, None], .85, hc); mouth = (np.abs(hz + .052) < .0045) & (hx > .345) & hd; hc = np.where(mouth[:, None], DARK * .6, hc); c = np.where(hd[:, None], hc, c)
        hoof = (z < .062) & ~hd; c = np.where(hoof[:, None], lin('#3a3028') * (1 + .5 * np.sin(z * 500))[:, None], c); smooth = hoof | nose & hd | eye | ud; k = np.where(smooth, .15, 1.) * np.where(hd, .6, 1.); c = c * (1 + k * (.85 * st + .45 * st2 + .35 * big))[:, None]; mud = step(.20, .06, z + .10 * big) * ~hd; c = mixc(c, lin('#5b4a36'), .5 * mud); return np.clip(c, .003, .85), (k * (.0022 * st + .0030 * st2)).astype(F32), np.where(eye, .1, np.where(nose & hd, .3, np.where(hoof, .5, .72))).astype(F32)


class Sheep(Beast):
    """Karayaka sheep: long white wool, black rings round the eyes, black nose, ears and spotted legs. graze: with the head in the grass."""
    def __init__(s, graze=False, seed=1, black=.0): Beast.__init__(s); s.g, s.seed, s.black = graze, seed, black; s.pitch = 62.0 if graze else 24.0; s.HEAD = V(.700, .035, .195) if graze else V(.560, 0, .800); s.yaw = 0.0 if graze else 30.0; s.R = rot_axis(V(0, 1, 0), math.radians(s.pitch)); s.build()
    def wp(s, P): return warp_yaw(P, (.36, 0), s.yaw, .34, .56) if s.yaw else AR(P)
    def loc(s, P): return AR((np.asarray(P, float) - s.HEAD) @ s.R)
    def wool(s, P):
        q = s.fold(P); d = Sweep([(-.470, 0, .560), (-.420, 0, .560), (-.300, 0, .555), (-.100, 0, .540), (.120, 0, .535), (.300, 0, .545), (.400, 0, .565), (.450, 0, .580)], V(0, 0, 1), [(.06, .08, .07, .07, 2), (.150, .165, .155, .155, 2.2), (.185, .205, .195, .195, 2.2), (.200, .235, .220, .220, 2.2), (.200, .230, .210, .210, 2.2), (.190, .205, .185, .185, 2.2), (.140, .160, .135, .135, 2.1), (.06, .07, .06, .06, 2)], 50)(P)
        nk = [(.330, 0, .560), (.450, .008, .470), (.560, .020, .350), (.650, .030, .245)] if s.g else [(.290, 0, .580), (.390, 0, .650), (.470, 0, .735), (.545, 0, .800)]; d = smin(d, Sweep(nk, V(0, 0, 1) if s.g else V(-.6, 0, .8), [(.150, .160, .140, .140, 2), (.120, .130, .115, .115, 2), (.095, .100, .090, .090, 2), (.062, .066, .060, .060, 2)], 30)(P), .06)
        for x, z0 in ((.270, .33), (-.300, .32)): d = smin(d, capsule(q, (x, .100, .45), (x + .01, .105, z0), .085, .052), .05)
        d = smin(d, Sweep([(-.440, 0, .620), (-.505, 0, .580), (-.525, .006, .440), (-.520, .010, .300), (-.515, .012, .215)], V(1, 0, 0), [(.050, .050, .045, .045, 2), (.045, .045, .042, .042, 2), (.040, .040, .042, .042, 2), (.030, .030, .034, .034, 2), (.010, .010, .012, .012, 2)], 30)(P), .035)
        f1, f2, r, _ = cells(AR(P * [1, 1, .72]), .062, .9, 3 + s.seed); lk = fbm(AR(P * [1, 1, .55]), 16, 3, .55, 5); return d - .020 * np.clip(1 - f1 / .040, 0, 1) - .018 * (lk - .5)
    def head(s, q):
        w = s.fold(q); d = Sweep([(-.030, 0, -.004), (.010, 0, .000), (.070, 0, .002), (.130, 0, -.006), (.185, 0, -.014), (.222, 0, -.020), (.240, 0, -.022)], V(0, 0, 1), [(.040, .046, .042, .042, 2), (.054, .062, .056, .056, 2.2), (.050, .064, .055, .055, 2.3), (.040, .050, .040, .040, 2.3), (.031, .036, .031, .031, 2.3), (.024, .027, .026, .026, 2.3), (.010, .012, .012, .012, 2)], 30)(q); d = smin(d, ellipsoid(w, (.072, .044, .018), (.026, .014, .014)), .012); d = smin(d, sphere(w, (.086, .0445, .008), .0135), .003); d = smax(d, -capsule(w, (.236, .010, -.012), (.228, .022, -.006), .0040, .0035), .003); d = smax(d, -box(w, V(.225, 0, -.034), V(.045, .05, .0013), .0005), .003)
        ear = Sweep([(.010, .046, .022), (.000, .080, .026), (-.006, .120, .012), (-.004, .148, -.006)], V(1, 0, -.3), [(.010, .010, .008, .008, 2), (.021, .019, .007, .007, 2.2), (.021, .020, .006, .006, 2.2), (.006, .006, .003, .003, 2)], 20)(w); return smin(d, ear, .008)
    def leg(s, P):
        q = s.fold(P); d = None
        for k, L in dict(F=[(.270, .100, .40), (.275, .100, .215), (.268, .100, .060), (.282, .100, .030)], B=[(-.300, .105, .40), (-.345, .108, .230), (-.318, .105, .062), (-.304, .105, .030)]).items():
            w = np.array(q); w[:, 0] = q[:, 0] - np.where(P[:, 1] > 0, .030, -.028) * (1 if k == 'F' else -1) * step(.40, .05, q[:, 2]); R = (.036, .0215, .0180, .0190); l = smin(capsule(w, L[0], L[1], R[0], R[1]), capsule(w, L[1], L[2], R[1], R[2]), .012); a = V(*L[3]); h = Sweep([a + V(-.004, 0, .022), a + V(.004, 0, 0), a + V(.010, 0, -.029)], V(1, 0, 0), [(.018, .017, .018, .018, 2.4), (.024, .019, .021, .021, 2.6), (.030, .022, .025, .025, 2.8)], 12)(w); h = smax(h, .001 - q[:, 2], .003); h = smax(h, -box(w, a + V(.03, 0, -.02), V(.025, .0018, .025), .0005), .002); l = smin(l, h, .005); l = smin(l, sphere(w, L[1], .0250), .012); d = l if d is None else np.minimum(d, l)
        return d
    def build(s):
        lo, hi = (-.62, -.34, -.01), (1.0, .42, 1.06); s.add('wool', lambda P: s.wool(s.wp(P)), lo, hi, s.white, 640, .0085, dens=1.0)
        g = lambda P: (lambda p: np.where(p[:, 0] > .40, s.head(s.loc(p)), 1.).astype(F32))(s.wp(P)); s.add('head', g, (.35, -.35, -.02), (1.0, .55, 1.06), s.face, 230, .0050, dens=1.7); s.add('leg', s.leg, (-.45, -.17, -.005), (.40, .17, .46), s.shank, 200, .0062, biggest=0, dens=1.1)
    def white(s, Q, X, N):
        P = AR(Q); f1, f2, r, _ = cells(AR(s.wp(P) * [1, 1, .72]), .062, .9, 3 + s.seed); e = np.clip(1 - f1 / .040, 0, 1); st = fbm(AR(P * [90, 90, 26]), 1.0, 3, .55, 5) - .5; big = fbm(P, 5, 3, .55, 9) - .5; c0 = lin('#e9e1cd') if s.black < .5 else lin('#4a3c32'); c = np.tile(c0, (len(P), 1)) * (.66 + .38 * e + .55 * st + .20 * big)[:, None]; c = mixc(c, lin('#8a7658'), .55 * step(.42, .28, P[:, 2] + .10 * big) + .20 * step(.0, .3, -big)); return np.clip(c, .004, .84), (.006 * st + .004 * e).astype(F32), np.full(len(P), .92, F32)
    def face(s, Q, X, N):
        q = s.loc(s.wp(AR(Q))); w = s.fold(q); x, y, z = w.T; n = fbm(q, 45, 3, .55, 3 + s.seed) - .5; c = np.tile(lin('#ece4d3'), (len(q), 1)) if s.black < .5 else np.tile(lin('#3a2e27'), (len(q), 1)); K_ = lin('#1b1613'); c = mixc(c, K_, step(.034, .026, np.hypot(x - .086, (z - .008) * 1.05 + .3 * np.maximum(y - .06, 0)) + .012 * n) * (y > .012)); c = mixc(c, K_, step(.178, .196, x + .03 * n)); c = mixc(c, K_, step(.074, .090, y + .03 * n)); c = c * (1 + 1.0 * (fbm(AR(q * [60, 190, 190]), 1, 2, .5, 4) - .5))[:, None]
        e = np.stack([x - .086, y - .0445, z - .008], 1); r = np.linalg.norm(e, axis=1); eye = (r < .0142) & (np.abs(e[:, 2]) < .0085) & (y > .048); c = np.where(eye[:, None], lin('#b98b35'), c); c = np.where((eye & (np.abs(e[:, 2]) < .0028) & (np.abs(e[:, 0]) < .0062))[:, None], .01, c); c = np.where((eye & (np.hypot(e[:, 0], e[:, 2] - .0045) < .0022))[:, None], .85, c); return np.clip(c, .004, .84), (.0008 * n).astype(F32), np.where(eye, .1, .75).astype(F32)
    def shank(s, Q, X, N): P = AR(Q); n = fbm(P, 22, 3, .55, 8 + s.seed); c = np.where((n > .53)[:, None], lin('#1f1915'), lin('#e4dac6')) if s.black < .5 else np.tile(lin('#30261f'), (len(P), 1)); c = c * (.75 + .5 * fbm(AR(P * [200, 200, 40]), 1, 2, .5, 4))[:, None]; c = np.where((P[:, 2] < .034)[:, None], lin('#2c241e'), c); c = mixc(c, lin('#5b4a36'), .6 * step(.12, .03, P[:, 2])); return np.clip(c, .004, .8), 0 * n, np.full(len(P), .8, F32)


def nrmr(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)


ANIMALS = dict(cow=lambda: Cow().mesh('cow', 1650, bell=1), sheep=lambda: Sheep(seed=1).mesh('sheep', 900), sheep_b=lambda: Sheep(graze=True, seed=2).mesh('sheep_b', 900))
