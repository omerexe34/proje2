"""Houses of the Black Sea kit (karadeniz): four konaks, two huts of the high pasture, the granary on posts, tea station, tea house, water mill.
Houses: left front corner at the origin, front in the plane y = 0; the rider comes from the left (-x) and sees the LEFT end wall best, then the front at a
shallow angle and the wide eaves from below. The granary is a prop with its centre at the origin."""
import math
import numpy as np
from PIL import ImageDraw
import kit_karadeniz_mats as M
import kit_street_parts as P
import surf as S
from kit_street_parts import C, Mat, canvas, sc, step, write
from kit_street_race import CREAM, INK
from kit_uludag_houses import beam, rbox
from kit_uludag_rocks import TAU, blades, rings, rockform
from kit_uludag_wood import T, painted, tubes
from shape import B

BASE = -4.0


class K:
    """Materials of one house."""
    def __init__(s, seed, wood='#694730', old='#7b5c42', board='#60422c', tile='#96503a', stone=None, white='#ebe4d4', age=.45):
        s.seed = seed; s.r = np.random.default_rng(seed); s.t = _T(); s.wood = M.chest(f'kw{seed}', wood, age, seed); s.old = M.chest(f'ko{seed}', old, .75, seed + 1); s.dark = M.chest(f'kd{seed}', '#3d291b', .15, seed + 2); s.soffit = M.chest(f'ks{seed}', '#8a6443', .12, seed + 3, run=0.); s.white = M.chest(f'kp{seed}', '#8a6a4c', .3, seed + 4, paint=white, wear=.30, run=.35); s.paint = white; s.sashes = {}; s.n = 0; s.lamps = (); s.tend = P.plain(f'ke{seed}', '#241811', .9, .1, vary=.5, scale=9.); s.stone = stone or M.rubble(f'kr{seed}', .38, seed=seed); s.quoin = M.dressed(f'kq{seed}', .9, .5, ('#8f8a7c', '#9b9586', '#837e72', '#a69f8e'), joint=.006, moss=.22, seed=seed + 5); s.tile = M.clay(f'kt{seed}', tile, seed=seed + 6); s.cap = M.tilecap(f'kc{seed}', tile, seed); s.boards = M.planks(f'kb{seed}', board, .20, 'v', .55, seed + 7); s.lying = M.planks(f'kl{seed}', board, .24, 'u', .55, seed + 8, lap=.022, length=3.1); s.hole = S.flat(f'kh{seed}', '#15120f', .9, .1, dirt=0.); s.iron = s.t.iron; s.leaf = s.t.leaf

    def sash(s, w, h, cols, rows, lit=False):
        """Picture of a whole window of this size (one material per size). lit: a lamp burns behind it."""
        key = (round(w, 2), round(h, 2), cols, rows, lit); return s.sashes.get(key) or s.sashes.setdefault(key, M.sash(f'kg{s.seed}_{len(s.sashes)}', w, h, cols, rows, s.paint, s.seed + len(s.sashes), lit=float(lit)))


class _T(T):
    """The timber things' materials, darker and wet for the Black Sea."""
    def __init__(s):
        super().__init__(); s.iron = P.shine('kd_iron', '#3c3d3e', .42, 2.2, .6, rust=.55); s.rock = M.rock('kd_stone', .55, 12); s.leaf = S.leaf('kd_leaf', '#2f5e20', '#6f9a3e', soft=.45); s.grass = S.leaf('kd_grass', '#315a1f', '#74983f', soft=.5); s.spray = M.spray('kd_spray'); s.pole = M.chest('kd_pole', '#7a5a3e', .7, 71); s.end = M.wet(rings('kd_end', '#a98458', '#6f4c30'), .8, .5); s.corn = P.plain('kd_corn', '#e2a11f', .42, .4, vary=.35, dirt=.5, scale=30.); s.husk = P.plain('kd_husk', '#d8c593', .8, .1, vary=.3, scale=20., soft=.4); s.pepper = P.plain('kd_pepper', '#b51d12', .28, .6, vary=.35, scale=14.); s.rope = P.plain('kd_rope', '#a8987a', .9, .1, grain=.5); s.wick = P.wicker('kd_wicker', '#857046', .042); s.can = P.shine('kd_can', '#878c8b', .64, 1.4, .7, rust=.35); s.jute = M.jute('kd_jute'); s.tea = M.tealeaves(); s.bark = M.wet(s.bark, .8, .5, .25); s.fern = M.frond(); s.logs = M.logs('kd_logs'); s.maize = M.maize(); s.ears = M.ears(); s.chili = M.chili(); s.strap = P.plain('kd_strap', '#5a4128', .8, .2, vary=.3)


def side(b, D, x=0.0): return b.at(x=x, y=D, rot=-90)                            # left end wall: x runs from the back (0) to the street (D)


# ---------------------------------------------------------------------------------------------------- windows, doors
def win(b, k, x, z, w=.78, h=1.25, y=0., cols=2, rows=3, depth=.11, trim='wood', sill=True, fr=None, curtain=None):
    """Small upright window: panes and painted sashes are one picture (M.sash), frame, head and sill are real pieces. trim: 'wood', 'white', 'stone' or None. Returns its hole."""
    k.n += 1; lit = k.n in k.lamps; curtain = curtain if curtain is not None or not lit else (.10, .31)[k.n % 2]      # k.lamps: which windows of a house are lit, counted in the order of the calls
    fr = fr or k.white; yg = y + depth - .045; b.face(((x, yg, z), (x + w, yg, z), (x + w, yg, z + h), (x, yg, z + h)), k.sash(w, h, cols, rows, lit), ((0, 0), (w, 0), (w, h), (0, h)), curtain)
    if trim in ('wood', 'white'):
        m = k.wood if trim == 'wood' else fr; q, o = .095, .055; [rbox(b, a, e, y - o, y + .02, z - .02, z + h, m, .006, 'btu', 'z') for a, e in ((x - q, x), (x + w, x + w + q))]; rbox(b, x - q - .05, x + w + q + .05, y - o - .035, y + .02, z + h, z + h + .125, m, .006, 'b')
        if sill: rbox(b, x - q - .05, x + w + q + .05, y - .105, y + .02, z - .085, z - .02, m, .008, 'b')
    elif trim == 'stone':
        q, o = .17, .045; [rbox(b, a, e, y - o, y + .02, z, z + h, k.quoin, .010, 'btu') for a, e in ((x - q, x), (x + w, x + w + q))]; rbox(b, x - q - .06, x + w + q + .06, y - o - .01, y + .02, z + h, z + h + .24, k.quoin, .014, 'b')
        if sill: rbox(b, x - q - .06, x + w + q + .06, y - .12, y + .02, z - .12, z, k.quoin, .014, 'b')
    return (x, x + w, z, z + h)


def slit(b, k, x, z, w=.5, h=.6, y=0., depth=.28, bars=3, stone=True):
    """Little barred window of a stable or cellar in a stone wall (one picture, set back into the wall)."""
    b.face(((x, y + .12, z), (x + w, y + .12, z), (x + w, y + .12, z + h), (x, y + .12, z + h)), M.barred(f'sl{k.seed}_{w}_{h}', w, h, bars, k.seed), ((0, 0), (w, 0), (w, h), (0, h)))
    if stone: rbox(b, x - .20, x + w + .20, y - .035, y + .03, z + h, z + h + .22, k.quoin, .014, 'b'); rbox(b, x - .12, x + w + .12, y - .06, y + .03, z - .10, z, k.quoin, .014, 'b')
    return (x, x + w, z, z + h)


def gate(b, k, x, z, w=1.6, h=2.1, y=0., depth=.24, leaves=2, m=None, frame='stone', arch=0.0, open_=0.0):
    """Heavy door of upright boards with ledges, ring. frame: 'stone' (lintel and jambs) or 'wood'."""
    m = m or k.old; yg = y + depth; b.quad((x, yg, z), (x + w, yg, z), (x + w, yg, z + h), (x, yg, z + h), k.dark); s = w / leaves
    for i in range(leaves):
        a0 = x + s * i; n = max(3, round(s / .20))
        for j in range(n): a = a0 + s * j / n; d = yg - .055 - .012 * b.r.random(); b.face(((a + .003, d, z), (a + s / n - .003, d, z), (a + s / n - .003, d, z + h), (a + .003, d, z + h)), m, ((z, 0), (z, s / n), (z + h, s / n), (z + h, 0)))
        for zz in (z + h * .14, z + h * .80): rbox(b, a0 + .03, a0 + s - .03, yg - .098, yg - .055, zz, zz + .12, k.wood, .006, 'b')
    e = x + s - .13 if leaves > 1 else x + .13; b.tube([(e + .050 * math.sin(t), yg - .085, z + h * .47 + .055 * math.cos(t)) for t in np.arange(6) * TAU / 6], .010, k.iron, 3, closed=True)
    if frame == 'stone': [rbox(b, a, e, y - .045, y + .03, z - .02, z + h, k.quoin, .015, 'btu') for a, e in ((x - .24, x), (x + w, x + w + .24))]; rbox(b, x - .34, x + w + .34, y - .06, y + .03, z + h, z + h + .30, k.quoin, .018, 'b')
    else: [rbox(b, a, e, y - .06, y + .03, z, z + h, k.wood, .008, 'btu', 'z') for a, e in ((x - .13, x), (x + w, x + w + .13))]; rbox(b, x - .22, x + w + .22, y - .085, y + .03, z + h, z + h + .16, k.wood, .010, 'b')
    return (x, x + w, z, z + h)


# ---------------------------------------------------------------------------------------------------- timber frame
def frame(b, k, x0, x1, z0, z1, posts, holes, fill, rails=(), braces=(), y=0., w=.15, o=.045, plate=(.20, .16), m=None):
    """Wall of a timber frame: filling, posts, plates at foot and head, rails (x0, x1, z), braces (xa, za, xb, zb)."""
    m = m or k.wood; b.wall(x0, x1, z0, z1, y, holes, fill, .11, m)
    for x in posts: rbox(b, x - w / 2, x + w / 2, y - o, y + .02, z0 + plate[0], z1 - plate[1], m, .008, 'btu', 'z')
    for za, zb, e in ((z0, z0 + plate[0], .03), (z1 - plate[1], z1, .015)): rbox(b, x0 - .05, x1 + .05, y - o - e, y + .02, za, zb, m, .010, 'b')
    for a, e, z in rails: rbox(b, a, e, y - o + .010, y + .02, z - .05, z + .05, m, .006, 'blr')
    for xa, za, xb, zb in braces: beam(b, (xa, y - o * .5 + .006, za), (xb, y - o * .5 + .006, zb), .10, o + .012, m, up=(0, -1, 0))


def quoins(b, k, z0, z1, x=0., y=0., h=.33, a=.50, e=.29, o=.022):
    """Corner stones, alternately long and short on both walls of the left front corner (two faces each)."""
    n = max(1, round((z1 - z0) / h)); h = (z1 - z0) / n
    for i in range(n):
        p, q = (a, e) if i % 2 else (e, a); za, zb = z0 + i * h + .005, z0 + (i + 1) * h - .005; rn = float(b.r.random()); d = o + .012 * rn; b.face(((x - d, y - d, za), (x + p, y - d, za), (x + p, y - d, zb), (x - d, y - d, zb)), k.quoin, None, rn); b.face(((x - d, y + q, za), (x - d, y - d, za), (x - d, y - d, zb), (x - d, y + q, zb)), k.quoin, None, rn)


# ---------------------------------------------------------------------------------------------------- roofs
def sheet(b, P4, mat, nu, nv, amp=.03, seed=0, sid=None, thick=0.):
    """Slope through four corners (eave left, eave right, ridge right, ridge left; may be a triangle) that has settled a little; uv in metres along the eave and up the slope."""
    a, c, d, e = (np.asarray(p, float) for p in P4); n = np.cross(c - a, (d + e) / 2 - a); n /= np.linalg.norm(n); u = (c - a) / np.linalg.norm(c - a); v = np.cross(n, u); r = np.random.default_rng(seed); J = r.normal(0, 1, (nv + 1, nu + 1)); J[0] *= .35; J[-1] *= .2; J[:, 0] *= .2; J[:, -1] *= .2; G = [[None] * (nu + 1) for _ in range(nv + 1)]; o = float(seed % 7)
    for j in range(nv + 1):
        for i in range(nu + 1): s, t = i / nu, j / nv; p = (a + (c - a) * s) * (1 - t) + (e + (d - e) * s) * t; G[j][i] = p + n * amp * (.6 * np.clip(J[j, i], -1.2, 1.2) - .5 * math.sin(math.pi * t) * math.sin(math.pi * s))
    sid = sid or b._sid()
    for j in range(nv):
        for i in range(nu): q = [G[j][i], G[j][i + 1], G[j + 1][i + 1], G[j + 1][i]]; b.face(q, mat, [((p - a) @ u + o, (p - a) @ v) for p in q], .5, False, sid)
    return G


def tile_ends(b, k, p, q, out, w=.205, r=.078, L=.17, dz=.0):
    """Lower ends of the cover tiles along an eave from p to q (five triangles each); out: direction outwards and down."""
    p, q, out = np.asarray(p, float), np.asarray(q, float), np.asarray(out, float); out /= np.linalg.norm(out); D = np.linalg.norm(q - p); t = (q - p) / D; up = np.cross(t, -out); up = up if up[2] > 0 else -up; n = int(D / w)
    for i in range(n):
        c = p + t * ((i + .5) * D / n) + up * (.002 + .010 * b.r.random()) + out * (.045 + .035 * b.r.random()); rr = r * (.94 + .12 * b.r.random()); A = [c + t * rr * math.cos(a) + up * rr * 1.08 * math.sin(a) for a in (math.pi, math.pi / 2, 0)]; Bk = [x - out * L for x in A]; sid = b._sid(); fl = np.dot(np.cross(A[1] - A[0], Bk[0] - A[0]), up) < 0; rn = float(b.r.random())
        for j in range(2): b.face((A[j + 1], A[j], Bk[j], Bk[j + 1]) if fl else (A[j], A[j + 1], Bk[j + 1], Bk[j]), k.cap, None, rn, False, sid)
        o = np.dot(np.cross(A[1] - A[0], A[2] - A[1]), out) > 0; b.face(A if o else A[::-1], k.tend, None, rn)


def caps_line(b, k, p, q, mat, r=.100, step_=.46, n=3):
    """Row of ridge tiles from p (low) to q (high): each one lies on the next."""
    p, q = np.asarray(p, float), np.asarray(q, float); L = np.linalg.norm(q - p); m = max(1, round(L / step_)); t = (q - p) / L; s = np.cross(t, (0, 0, 1.)); s /= np.linalg.norm(s); u = np.cross(s, t)
    for i in range(m):
        a, e = p + t * L * i / m, p + t * L * (i + 1.10) / m; rn = float(b.r.random()); sid = b._sid(); ang = np.linspace(-.05, math.pi + .05, n); A = [a + u * -.02 + (s * math.cos(x) + u * math.sin(x)) * r * 1.14 for x in ang]; E = [e + u * -.02 + (s * math.cos(x) + u * math.sin(x)) * r * .90 for x in ang]
        for j in range(n - 1): b.face((A[j], E[j], E[j + 1], A[j + 1]), mat, None, rn, False, sid)
        b.face(A[::-1], mat, None, rn * .5, True)


def hip(b, k, x0, x1, y0, y1, z, pitch, mat, over=1.2, t=.17, kind='clay', raft=.62, seed=0, cap=None, soffit=None, fascia=None, amp=.035, ends=True):
    """Hipped roof with the ridge along x. Flat eaves of boards on joists that you see from below, facia board, tile ends or tin edge, ridge and hip caps. z: top of the walls. Returns the height of the ridge."""
    X0, X1, Y0, Y1 = x0 - over, x1 + over, y0 - over, y1 + over; ze = z + t; half = (Y1 - Y0) / 2; ym = (Y0 + Y1) / 2; zr = ze + half * pitch; a, e = X0 + half * .98, X1 - half * .98; a, e = (a, e) if e > a else ((X0 + X1) / 2 - .05, (X0 + X1) / 2 + .05); sf = soffit or k.soffit; fa = fascia or k.old; cap = cap or k.cap
    g = .10 if kind == 'clay' else .06; E = [(X0 - g, Y0 - g, ze - g * pitch), (X1 + g, Y0 - g, ze - g * pitch), (X1 + g, Y1 + g, ze - g * pitch), (X0 - g, Y1 + g, ze - g * pitch)]; R0, R1 = (a, ym, zr), (e, ym, zr); nu = max(4, round((X1 - X0) / 1.3))
    sheet(b, (E[0], E[1], R1, R0), mat, nu, 4, amp, seed + 1); sheet(b, (E[3], E[0], R0, R0), mat, max(4, round((Y1 - Y0) / 1.3)), 4, amp, seed + 2); b.face((E[2], E[3], R0, R1), mat, ((0, 0), (E[2][0] - E[3][0], 0), (3, 5), (1, 5))); b.face((E[1], E[2], R1), mat, ((0, 0), (E[2][1] - E[1][1], 0), (3, 5)))
    for p, q, r in ((E[0], E[1], 0), (E[3], E[0], 1), (E[1], E[2], 2)): b.face([(v[0], v[1], v[2] - .055) for v in (p, q)] + [q, p], cap if kind == 'clay' else k.rim if hasattr(k, 'rim') else cap, None, .4)
    n = max(2, round(over / .17))                                                 # boards of the eaves, seen from below: along the front, along the left end
    for i in range(n): c0, c1 = over * i / n + .004, over * (i + 1) / n - .004; h_ = z - .002 * (i % 2); b.quad((X0 + c0, Y0 + c1, h_), (X1, Y0 + c1, h_), (X1, Y0 + c0, h_), (X0 + c0, Y0 + c0, h_), sf); b.face(((X0 + c0, Y1, h_), (X0 + c1, Y1, h_), (X0 + c1, Y0 + c1, h_), (X0 + c0, Y0 + c0, h_)), sf, ((0, 0), (0, .2), (Y1 - Y0, .2), (Y1 - Y0, 0)))
    b.quad((X0, Y1, z + .012), (X1, Y1, z + .012), (X1, Y0, z + .012), (X0, Y0, z + .012), k.dark)
    m = round((X1 - X0 - .3) / raft); [rbox(b, x - .04, x + .04, Y0 + .05, y0 + .04, z - .105, z - .003, fa, .006, 'tb', 'y') for x in np.linspace(X0 + .15, X1 - .15, m + 1)]; m = round((Y1 - Y0 - over) / raft); [rbox(b, X0 + .05, x0 + .04, y - .04, y + .04, z - .105, z - .003, fa, .006, 'tr') for y in np.linspace(y0 + .12, Y1 - .1, m)]
    rbox(b, X0 - .03, X1 + .03, Y0 - .03, Y0 + .02, z - .045, ze + .0, fa, .008, 'b'); rbox(b, X0 - .03, X0 + .02, Y0 - .03, Y1, z - .045, ze + .0, fa, .008, 'r', 'y'); rbox(b, X1 - .02, X1 + .03, Y0, Y1, z - .045, ze, fa, .008, 'l', 'y')
    if kind == 'clay' and ends: s = pitch; tile_ends(b, k, E[0], E[1], (0, -1, -s)); tile_ends(b, k, (E[3][0], E[3][1] - over, E[3][2]), E[0], (-1, 0, -s))
    if kind == 'clay': caps_line(b, k, E[0], R0, cap); caps_line(b, k, E[1], R1, cap); caps_line(b, k, R0, R1, cap); caps_line(b, k, E[3], R0, cap)
    else: [tubes(b, p, q, .055, .055, cap, None, 6) for p, q in ((E[0], R0), (E[1], R1), (R0, R1), (E[3], R0))]
    return zr


def saddle(b, k, x0, x1, y0, y1, z, pitch, mat, over=.9, left=.8, right=.6, t=.12, kind='tin', raft=.7, seed=0, cap=None, amp=.03, soffit=None, barge=None, batten=False):
    """Saddle roof, ridge along x, open rafters. z: top of the walls at front and back. Returns (height of the eave, of the ridge)."""
    ym = (y0 + y1) / 2; s = pitch; zr = z + (ym - y0) * s + t; ze = z - over * s + t; X0, X1 = x0 - left, x1 + right; sf = soffit or k.soffit; bg = barge or k.old; cap = cap or k.cap; nu = max(4, round((X1 - X0) / 1.4))
    sheet(b, ((X0, y0 - over, ze), (X1, y0 - over, ze), (X1, ym, zr), (X0, ym, zr)), mat, nu, 4, amp, seed + 1); sheet(b, ((X1, y1 + over, ze), (X0, y1 + over, ze), (X0, ym, zr), (X1, ym, zr)), mat, nu, 4, amp, seed + 2); d = t - .02
    L = math.hypot(ym - y0 + over, zr - ze); b.face(((X0, ym, zr - d), (X1, ym, zr - d), (X1, y0 - over, ze - d), (X0, y0 - over, ze - d)), sf, ((0, L), (X1 - X0, L), (X1 - X0, 0), (0, 0))); b.face(((X1, ym, zr - d), (X0, ym, zr - d), (X0, y1 + over, ze - d), (X1, y1 + over, ze - d)), sf, ((0, L), (X1 - X0, L), (X1 - X0, 0), (0, 0)))
    b.quad((X0, y0 - over - .005, ze - d), (X1, y0 - over - .005, ze - d), (X1, y0 - over - .005, ze - .01), (X0, y0 - over - .005, ze - .01), bg)
    for ya, za in ((y0 - over, ze), (y1 + over, ze)): beam(b, (X0 + .02, ya, za - d * .7), (X0 + .02, ym, zr - d * .7), .05, d + .11, bg); beam(b, (X1 - .02, ya, za - d * .7), (X1 - .02, ym, zr - d * .7), .05, d + .11, bg)
    n = round((X1 - X0 - .3) / raft)
    for x in np.linspace(X0 + .2, X1 - .2, n + 1): beam(b, (x, y0 - over + .05, ze - d - .055), (x, y0 + .06, ze - d - .055 + (over + .01) * s), .085, .11, k.wood)
    for y in (y0 + .06, y0 + (ym - y0) * .5, ym, y1 - (y1 - ym) * .5, y1 - .06): zz = z + min(y - y0, y1 - y) * s; rbox(b, X0 + .06, x0 + .06, y - .07, y + .07, zz - .17, zz - .01, k.wood, .010, 'r')
    if kind == 'clay': caps_line(b, k, (X0 - .02, ym, zr + .0), (X1, ym, zr + .0), cap); tile_ends(b, k, (X0, y0 - over, ze), (X1, y0 - over, ze), (0, -1, -s))
    else:
        for sg in (-1, 1): q = [(X0 - .03, ym, zr + .045), (X1 + .03, ym, zr + .045), (X1 + .03, ym + sg * .20, zr + .045 - .20 * s), (X0 - .03, ym + sg * .20, zr + .045 - .20 * s)]; b.face(q if sg > 0 else q[::-1], cap, None, .5)
    return ze, zr


def chimney(b, k, x, y, z0, z1, w=.62, m=None):
    b.smoke = getattr(b, 'smoke', []) + [(x, y, z1 + .45)]; m = m or k.stone; b.box(x - w / 2, x + w / 2, y - w / 2, y + w / 2, z0, z1, m, 'du'); rbox(b, x - w / 2 - .07, x + w / 2 + .07, y - w / 2 - .07, y + w / 2 + .07, z1, z1 + .10, k.quoin, .02); [b.box(x + a - .06, x + a + .06, y + c - .06, y + c + .06, z1 + .10, z1 + .30, m, 'du') for a in (-w * .38, w * .38) for c in (-w * .38, w * .38)]; rbox(b, x - w / 2 - .12, x + w / 2 + .12, y - w / 2 - .12, y + w / 2 + .12, z1 + .30, z1 + .37, k.quoin, .02); rockform(b, x + .05, y, z1 + .42, .17, .14, .08, k.t.rock, int(x * 7), 1, 8, .1, low=-9)


# ---------------------------------------------------------------------------------------------------- gallery
def gallery(b, k, x0, x1, z, zt, out=.95, y=0., posts=(), rail=.90, fill='sawn', left=True, right=True, open_=(), m=None, frieze=True, brackets=True, seed=0, fr=None):
    """Gallery in front of the wall plane y: floor on joists, posts up to zt, carved rail, frieze between the posts. open_: (a, e) gaps of the rail."""
    m = m or k.old; ya = y - out; n = max(2, round((x1 - x0) / .55))
    for x in np.linspace(x0 + .08, x1 - .08, n + 1): rbox(b, x - .05, x + .05, ya - .13, y + .02, z - .19, z - .05, k.wood, .008, 'bt', 'y')
    rbox(b, x0 - .04, x1 + .04, ya - .06, ya + .10, z - .05, z, m, .004, 'b'); b.quad((x0 - .04, ya + .10, z), (x1 + .04, ya + .10, z), (x1 + .04, y, z), (x0 - .04, y, z), k.lying); b.quad((x0, y, z - .052), (x1, y, z - .052), (x1, ya, z - .052), (x0, ya, z - .052), k.dark)
    if brackets:
        for x in posts:
            if x0 - .01 <= x <= x1 + .01: beam(b, (x, y - .01, z - .95), (x, ya + .08, z - .20), .10, .11, k.wood)
    for x in posts:
        rbox(b, x - .055, x + .055, ya - .055, ya + .055, z, zt, m, .010, 'tu', 'z'); rbox(b, x - .075, x + .075, ya - .075, ya + .075, z, z + .09, m, .008, 'u'); rbox(b, x - .075, x + .075, ya - .075, ya + .075, z + rail + .03, z + rail + .08, m, .008, 'u')
        b.prism([(x - .30, zt), (x - .30, zt - .05), (x - .17, zt - .10), (x - .06, zt - .20), (x + .06, zt - .20), (x + .17, zt - .10), (x + .30, zt - .05), (x + .30, zt)][::1], ya - .045, ya + .045, m)
    rbox(b, x0 - .06, x1 + .06, ya - .07, ya + .07, zt, zt + .15, m, .010); rail_(b, k, [(a, ya) for a in (x0, x1)], z, rail, fill, m, open_, seed, fr)
    if left: rail_(b, k, [(x0, y), (x0, ya)], z, rail, fill, m, (), seed + 1, fr); rbox(b, x0 - .05, x0 + .05, ya, y, zt, zt + .13, m, .008, '', 'y')
    if right: rail_(b, k, [(x1, y), (x1, ya)], z, rail, fill, m, (), seed + 2, fr)
    if frieze and fr:
        ps = sorted(posts)
        for a, e in zip(ps[:-1], ps[1:]): zz = zt - .02; h_ = .24; L = e - a - .11; b.quad((a + .055, ya - .012, zz - h_), (e - .055, ya - .012, zz - h_), (e - .055, ya - .012, zz), (a + .055, ya - .012, zz), fr)


def rail_(b, k, line, z, h, fill, m, open_=(), seed=0, fr=None):
    """Rail with balusters from line[0] to line[1] (outside to the right-hand side of the walking direction ... towards the street)."""
    (xa, ya), (xb, yb) = line; L = math.hypot(xb - xa, yb - ya); M4, _ = P.frame((xa, ya, z), (xb, yb, z))
    with b.at(m=M4):
        def on(u): return not any(a <= u + (xa if abs(xb - xa) > .1 else 0) <= e for a, e in open_)
        cuts = [0.] + sorted(q - xa for g in open_ for q in g if abs(xb - xa) > .1) + [L]
        for a, e in zip(cuts[::2], cuts[1::2]): rbox(b, a, e, -.045, .045, h - .055, h, m, .010, 'lr'); rbox(b, a, e, -.028, .028, .09, .15, m, .006, 'lr')
        if fill == 'fret' and fr:
            for a, e in zip(cuts[::2], cuts[1::2]):
                for s, fl in ((-.012, 0), (.012, 1)): q = [(a, s, .15), (e, s, .15), (e, s, h - .055), (a, s, h - .055)]; t = [(a, 0), (e, 0), (e, .42), (a, .42)]; b.face(q[::-1] if fl else q, fr, t[::-1] if fl else t, .4)
            return
        w = {'sawn': .135, 'bar': .135, 'plank': .125}[fill]; n = int(L / w)
        for i in range(n):
            u = (i + .5) * L / n
            if not on(u): continue
            if fill == 'bar': b.box(u - .017, u + .017, -.017, .017, .15, h - .055, m, 'tu'); continue
            z0, z1 = .15, h - .055; H_ = z1 - z0; prof = ((0, .032), (.30, .024), (.52, .056), (.76, .022), (1, .040)) if fill == 'sawn' else ((0, .047), (1, .047)); R_ = [(u + a, z0 + H_ * t) for t, a in prof]; L_ = [(u - a, z0 + H_ * t) for t, a in prof][::-1]; q = R_ + L_; o = float(b.r.uniform(0, 30)); rn = float(b.r.random()); pts = [(x, -.011, zz) for x, zz in q]; b.face(pts, m, [(zz + o, x) for x, zz in q], rn)


# ---------------------------------------------------------------------------------------------------- things people hang up and leave there
def roll(b, pts, radii, mat, n=6):
    """Lumpy round roll along points (uv: turns, metres), closed at its end by getting thin."""
    L = np.concatenate([[0], np.cumsum([math.dist(p, q) for p, q in zip(pts[:-1], pts[1:])])]); sid = b._sid(); rn = float(b.r.random()); R_ = [[(p[0] + r * math.cos(TAU * j / n), p[1] + r * math.sin(TAU * j / n), p[2]) for j in range(n + 1)] for p, r in zip(pts, radii)]
    for i in range(len(pts) - 1):
        for j in range(n): b.face((R_[i + 1][j], R_[i + 1][j + 1], R_[i][j + 1], R_[i][j]), mat, ((j / n, L[i + 1]), ((j + 1) / n, L[i + 1]), ((j + 1) / n, L[i]), (j / n, L[i])), rn, False, sid)


def cob(b, k, p, d, L=.22, r=.040, seed=0):
    """One ear of maize from p in the direction d, with the husk turned back (seven triangles)."""
    p, d = np.asarray(p, float), np.asarray(d, float); d /= np.linalg.norm(d); s = np.cross(d, (.31, .85, .42)); s /= np.linalg.norm(s); u = np.cross(d, s); R_ = [p + d * L * .42 + r * (s * math.cos(TAU * j / 3) + u * math.sin(TAU * j / 3)) for j in range(3)]; tip = p + d * L; sid = b._sid(); rn = float(b.r.random())
    for j in range(3): c = (j + 1) % 3; b.face((R_[j], R_[c], tip), k.t.corn, None, rn, True, sid); b.face((R_[c], R_[j], p), k.t.corn, None, rn, True, sid)
    w = np.array([d[0], d[1], 0.]); v = np.cross(d, w + 1e-3); v /= np.linalg.norm(v); b.face((p + v * .026, p - v * .026, p - d * L * .45 + w * .10), k.t.husk, None, rn)


def corn(b, k, x, y, z, L=.75, n=None, seed=0):
    """Plait of maize hanging from (x, y, z): tiers of ears that stand out below like the scales of a cone (M.ears), at its end a few single ones."""
    r = np.random.default_rng(seed + 5); T_ = max(3, round(L / .15)); h = (L - .05) / T_; n = 6; ox, oy = 0., 0.
    for t in range(T_):
        z1 = z - .03 - h * t; z0 = z1 - h * 1.30; e = .80 + .32 * math.sin(math.pi * (t + .7) / (T_ + .5)); a0 = r.uniform(0, 6); q = [[(x + ox + R_ * e * r.uniform(.90, 1.12) * math.cos(a0 + TAU * i / n), y + oy + R_ * e * r.uniform(.90, 1.12) * math.sin(a0 + TAU * i / n), zz + (r.uniform(-.015, .015) if zz == z0 else 0)) for i in range(n)] for R_, zz in ((.102, z0), (.046, z1))]; sid = b._sid(); rn = float(r.random()); ox += r.uniform(-.010, .010); oy += r.uniform(-.010, .010)
        for i in range(n): j = (i + 1) % n; b.face((q[0][i], q[0][j], q[1][j], q[1][i]), k.t.ears, ((i / n, 0), ((i + 1) / n, 0), ((i + 1) / n, 1), (i / n, 1)), rn, False, sid)
    for i in range(3): a = i * 2.1 + r.uniform(-.3, .3); cob(b, k, (x + .03 * math.cos(a), y + .03 * math.sin(a), z - L + .06), (math.cos(a) * .32, math.sin(a) * .32, -1.), r.uniform(.16, .22), .034)


def peppers(b, k, x, y, z, L=.7, seed=0):
    """String of dried red peppers: a roll with the peppers in its picture and some real ones that stand out."""
    r = np.random.default_rng(seed + 9); n = max(4, int(L / .12)); m = 3; b.tube([(x, y, z), (x, y, z - .08)], .006, k.t.rope, 3); roll(b, [(x + r.uniform(-.010, .010), y, z - .05 - (L - .05) * i / m) for i in range(m + 1)], [.022, .052, .048, .016], k.t.chili, 5)
    for i in range(n):
        a = i * 2.4 + r.uniform(-.4, .4); p = np.array([x, y, z - .12 - (L - .16) * i / n]); d = np.array([math.cos(a) * .75, math.sin(a) * .75, -.72]); d /= np.linalg.norm(d); l = r.uniform(.11, .14); s = np.cross(d, (0, 0, 1.)); s /= np.linalg.norm(s); u = np.cross(d, s); w = .019; R_ = [p + d * l * .22 + w * (s * math.cos(v) + u * math.sin(v)) for v in (0, 2.094, 4.189)]; t = p + d * l + np.array([0, 0, -.015]); rn = float(r.random()); sid = b._sid()
        for j in range(3): b.face((R_[j], R_[(j + 1) % 3], t), k.t.pepper, None, rn, True, sid)


def washing(b, k, p, q, items, sag=.08, seed=0, back=None):
    """Clothes line with pieces: (position 0..1, width, length, material, kind)."""
    p, q = np.asarray(p, float), np.asarray(q, float); L = P.rope(p, q, sag, 10); b.tube(L, .006, k.t.rope, 3); at = lambda t: p + (q - p) * t - np.array([0, 0, sag * 4 * t * (1 - t)]); D = np.linalg.norm(q - p); r = np.random.default_rng(seed); n = np.cross((q - p) / D, (0, 0, 1.))
    for t, w, l, m, kd in items:
        s = w / D / 2; ph = r.uniform(0, 6)
        def f(u, v, t=t, s=s, l=l, ph=ph, kd=kd): c = at(t - s + 2 * s * u); k_ = 1 - v; w_ = {'sheet': 1., 'shirt': 1., 'trouser': 1.}[kd]; return c + (q - p) / D * (u - .5) * w_ * 0 + n * (.045 * math.sin(u * 7 + ph) * k_ + .10 * k_ * math.sin(ph)) + np.array([0, 0, -l * k_])
        P.cloth2(b, lambda u, v: f(u, v), 4, 2, m, back or m, .022)                    # the baker lights the cloth as the round shape it stands for: thinner, and it would shade itself
        if kd == 'shirt':
            for sg, u in ((-1, 0.), (1, 1.)): a = f(u, 1.); e = f(u, .62); o = (q - p) / D * sg * w * .34; P.cloth2(b, (lambda a=a, e=e, o=o, sg=sg: (lambda u, v: (e + (a - e) * v) + o * (u if sg > 0 else (1 - u)) + np.array([0, 0, -.30 * l * (u if sg > 0 else 1 - u)])))(), 1, 1, m, back or m, .014)
        for u in (.08, .92): c = at(t - s + 2 * s * u); b.box(c[0] - .008, c[0] + .008, c[1] - .014, c[1] + .014, c[2] - .03, c[2] + .02, k.t.husk)


def kilim(name, seed=0):
    """Flat-woven rug: a row of diamonds with hooks on madder red, a toothed border (uv 0…1)."""
    im = canvas(144, 192, '#8a2a20'); d = ImageDraw.Draw(im); W, H_ = im.size; cr, nv, oc, gn = '#e6d8ba', '#25304a', '#c48a34', '#43604a'; d.rectangle([0, 0, W, 9], fill=nv); d.rectangle([0, H_ - 10, W, H_], fill=nv); d.rectangle([0, 0, 9, H_], fill=nv); d.rectangle([W - 10, 0, W, H_], fill=nv)
    for i in range(16): y = 12 + i * 10.6; [d.polygon([(x0, y), (x0 + s_ * 11, y + 5), (x0, y + 10)], fill=cr if i % 2 else oc) for x0, s_ in ((10, 1), (W - 11, -1))]
    for i in range(3):
        cx, cy = W / 2, 42 + i * 54
        for r_, c in ((27, cr), (23, nv), (18, oc if i % 2 else gn), (12, cr), (7, '#8a2a20')): d.polygon([(cx - r_ * 1.35, cy), (cx, cy - r_), (cx + r_ * 1.35, cy), (cx, cy + r_)], fill=c)
        for s_ in (-1, 1): d.polygon([(cx + s_ * 44, cy + 27), (cx + s_ * 34, cy + 20), (cx + s_ * 44, cy + 13), (cx + s_ * 54, cy + 20)], fill=oc)
    a = C_(im)

    def f(q): u, v = np.clip(q.uv[:, 0], 0, .999), np.clip(q.uv[:, 1], 0, .999); c = a[((1 - v) * a.shape[0]).astype(int).clip(0, a.shape[0] - 1), (u * a.shape[1]).astype(int)]; n = q.fbm(4, 4, .6, seed); t = np.sin(v * 520) * .5 + .5; return dict(c=sc(c, (.74 + .4 * n) * (.86 + .2 * t) * (1 - .5 * step(q.ao, .1, .9))), h=.0015 * t + .006 * n, paint=0., rough=.9)
    return Mat(name, f, avg=C('#7a3a2a'), rough=.9, spec=.15)


def sepet(b, k, x, y, z, s=1.0, full=None, rot=0):
    """Tall tea basket that is carried on the back, with its straps; full: heaped with leaves."""
    with b.at(x=x, y=y, z=z, rot=rot):
        n = 9; a = [TAU * i / n for i in range(n + 1)]; P_ = lambda i, r, h: (r * s * math.cos(a[i]), r * s * .88 * math.sin(a[i]), h * s); c = TAU * .22 * s; sid = b._sid(); w = k.t.wick; T_ = [(.150, .0), (.225, .27), (.268, .555)]
        for i in range(n):
            u0, u1 = c * i / n, c * (i + 1) / n
            for (r0, h0), (r1, h1) in zip(T_[:-1], T_[1:]): b.face((P_(i, r0, h0), P_(i + 1, r0, h0), P_(i + 1, r1, h1), P_(i, r1, h1)), w, ((u0, h0 * s), (u1, h0 * s), (u1, h1 * s), (u0, h1 * s)), .5, False, sid)
            b.face((P_(i, .284, .545), P_(i + 1, .284, .545), P_(i + 1, .256, .590), P_(i, .256, .590)), w, ((u0, 0), (u1, 0), (u1, .03), (u0, .03)), .9, False, sid + 1)
            if not full: b.face((P_(i + 1, .256, .590), P_(i, .256, .590), P_(i, .205, .30), P_(i + 1, .205, .30)), w, ((u1, .5), (u0, .5), (u0, .2), (u1, .2)), .1, False, sid + 1)
        if full:
            r = np.random.default_rng(int(x * 50) & 1023); m = [(.150 + .03 * r.random(), .66 + .03 * r.random()) for _ in range(n)]; m.append(m[0]); s2 = b._sid(); top = (.01 * s, 0, .725 * s)
            for i in range(n): p, q, e, f = P_(i, .256, .575), P_(i + 1, .256, .575), P_(i + 1, *m[i + 1]), P_(i, *m[i]); b.face((p, q, e, f), k.t.tea, None, .5, False, s2); b.face((f, e, top), k.t.tea, None, .5, False, s2)
        for q in (-.10, .10): L = [(q * s, -.232 * s, .52 * s), (q * 1.25 * s, -.315 * s, .34 * s), (q * s, -.185 * s, .10 * s)]; [b.face(((p[0] - .02 * s, *p[1:]), (e[0] - .02 * s, *e[1:]), (e[0] + .02 * s, *e[1:]), (p[0] + .02 * s, *p[1:])), k.t.strap) for p, e in zip(L[:-1], L[1:])]


def milkcan(b, k, x, y, z, s=1.):
    """Dented milk can of tinned iron with two handles."""
    b.lathe([(.150 * s, 0), (.160 * s, .36 * s), (.088 * s, .48 * s), (.088 * s, .55 * s), (.118 * s, .575 * s), (.110 * s, .615 * s), (0, .64 * s)], k.t.can, 8, x, y, z)
    for q in (-1, 1): L = [(x + q * .155 * s, z + .33 * s), (x + q * .215 * s, z + .42 * s), (x + q * .10 * s, z + .50 * s)]; [b.face(f, k.t.can) for (xa, za), (xc, zc) in zip(L[:-1], L[1:]) for f in (((xa, y - .02 * s, za), (xa, y + .02 * s, za), (xc, y + .02 * s, zc), (xc, y - .02 * s, zc)), ((xc, y - .02 * s, zc), (xc, y + .02 * s, zc), (xa, y + .02 * s, za), (xa, y - .02 * s, za)))]


def firewood(b, k, x0, x1, z0, z1, y=0., d=.46, seed=0, size=.088):
    """Stack of split logs against a wall, cut ends to the street: most of them are the picture of the front (M.logs), the uneven top row and some that stand out are real."""
    r = np.random.default_rng(seed); yf, zt = y - d, z1 - size * 1.5; w = x1 - x0; o = seed * 1.7; b.face(((x0, yf, z0), (x1, yf, z0), (x1, yf, zt), (x0, yf, zt)), k.t.logs, ((o, 0), (o + w, 0), (o + w, zt - z0), (o, zt - z0))); b.quad((x0, y, z0), (x0, yf, z0), (x0, yf, zt), (x0, y, zt), k.t.bark); b.quad((x0, yf, zt), (x1, yf, zt), (x1, y, zt), (x0, y, zt), k.dark)
    def log(x, z, q, ya, m):
        n = int(r.integers(4, 7)); a0 = r.uniform(0, 6); pts = [(x + q * r.uniform(.85, 1.1) * math.cos(a0 + TAU * i / n), z + q * r.uniform(.8, 1.05) * math.sin(a0 + TAU * i / n)) for i in range(n)]; rn = float(r.random()); b.face([(p, ya, h) for p, h in pts], k.t.end, [(p - x + .05, h - z + .05) for p, h in pts], rn)
        for i in range(n): (p0, h0), (p1, h1) = pts[i], pts[(i + 1) % n]; (h0 + h1 > 2 * z - q * .3 or p0 + p1 < 2 * x - q) and b.face(((p1, ya, h1), (p0, ya, h0), (p0, ya + m, h0), (p1, ya + m, h1)), k.t.bark if i % 2 else k.old, None, rn)
    x = x0 + size
    while x < x1 - size * .5: q = size * r.uniform(.85, 1.2); log(x, zt + q * .62, q, yf - r.uniform(-.02, .05), .34); x += q * 1.02 + size * r.uniform(.82, 1.0)
    for i in range(int(w * (zt - z0) * 3.2)): log(r.uniform(x0 + size, x1 - size), r.uniform(z0 + size, zt - size), size * r.uniform(.8, 1.05), yf - r.uniform(.04, .09), .10)
    for x in (x0 - .05, x1 + .02): beam(b, (x, yf + .05, z0 - .1), (x, yf + .05, z1 + .12), .06, .06, k.old)


def tin_pot(b, k, x, y, z, s=1., seed=0, flower='#d8352a', m=None):
    """Old oil tin with a geranium: a round bush of leaf patches with heads of blossoms, some leaves hang over the rim."""
    r = np.random.default_rng(seed); m = m or P.plain(f'kd_tin{seed % 3}', ('#3d6c6b', '#b39a48', '#a4a8a3')[seed % 3], .66, .3, vary=.3, dirt=.9, scale=9.); b.box(x - .10 * s, x + .10 * s, y - .10 * s, y + .10 * s, z, z + .23 * s, m, 'ut'); g = M.geranium('kd_ger' + flower[1:], flower, 5)
    for i, (nx, ny, nz, u, v, h, q) in enumerate(((-1, .25, .40, -.09, .02, .30, .150), (-.45, -1, .30, -.05, -.08, .29, .165), (.55, -.9, .35, .06, -.07, .33, .150), (.0, -.25, 1, .0, .0, .43, .165), (-.6, -.5, .75, -.04, -.03, .39, .150))): leafy(b, g, (x + u * s, y + v * s, z + (h + r.uniform(-.02, .03)) * s), (nx + r.normal(0, .12), ny + r.normal(0, .12), nz), q * s * r.uniform(.92, 1.10), seed * 31 + i, 9, False)
    leafy(b, g, (x - .02 * s, y - .115 * s, z + .20 * s), (-.2, -1, .15), .085 * s, seed * 31 + 7, 7, False, 1.35)


def ferns(b, k, pts, seed=0, L=.42, n=7, m=5):
    """Ferns: arching fronds with real pointed leaflets (two triangles for each pair; m pairs and a tip)."""
    r = np.random.default_rng(abs(int(seed)))
    for x, y, z in pts:
        for i in range(n):
            a = TAU * i / n + r.uniform(-.35, .35); l = L * r.uniform(.75, 1.25); d = np.array([math.cos(a), math.sin(a), 0]); s = np.array([-d[1], d[0], 0]); o = np.array([x, y, z]); st = r.uniform(.85, 1.30); c = lambda t: o + d * l * t + np.array([0, 0, l * (st * t - 1.08 * t * t)]); rn = float(r.random()); sid = b._sid()
            for j in range(m):
                t0, t1 = .10 + .84 * j / m, .10 + .84 * (j + 1.12) / m; tm = t0 + .62 * (t1 - t0) + .05; w = l * .27 * (1 - abs(tm - .36) / .72) ** .8; p, q = c(t0), c(t1); lift = np.array([0, 0, -.18 * w])
                for sg in (1, -1): e = c(tm) + s * sg * w + lift; b.face((q, e, p) if sg > 0 else (p, e, q), k.t.fern, ((.5, t1), (.5 + .5 * sg, tm), (.5, t0)) if sg > 0 else ((.5, t0), (.5 + .5 * sg, tm), (.5, t1)), rn, False, sid)


def leafy(b, m, c, n, r, seed=0, k=8, two=True, sq=1.0):
    """Spray of small leaves: a patch with a ragged outline facing n (the single leaves are in the picture, M.spray)."""
    q = np.random.default_rng(seed); c, n = np.asarray(c, float), np.asarray(n, float); n = n / np.linalg.norm(n); t = np.cross((0, 0, 1.) if abs(n[2]) < .92 else (0, 1., 0), n); t /= np.linalg.norm(t); w = np.cross(n, t); a0 = q.uniform(0, TAU); A = []; o = q.uniform(0, 9, 2); rn = float(q.random()); sid = b._sid()
    for i in range(k): a = a0 + TAU * (i + q.uniform(-.28, .28)) / k; rr = r * (q.uniform(.92, 1.16) if i % 2 else q.uniform(.62, .84)); u, v = rr * math.cos(a), rr * math.sin(a) * sq; A.append((c + t * u + w * v - n * q.uniform(.05, .30) * r, (u + o[0], v + o[1])))
    for i in range(k): p, e = A[i], A[(i + 1) % k]; b.face((c, p[0], e[0]), m, (tuple(o), p[1], e[1]), rn, False, sid); two and b.face((c - n * .014, e[0] - n * .014, p[0] - n * .014), m, (tuple(o), e[1], p[1]), rn, False, sid + 1)


def foot(b, k, w, D, seed, n=60, back=True, skip=()):
    """Grass, ferns, nettles and stones where the walls meet the ground."""
    r = np.random.default_rng(seed); free = lambda x: not any(a < x < e for a, e in skip); X = [0.] + sorted(v for g in skip for v in g) + [w]; [blades(b, k.t.grass, [(a, -.08, 0), (e, -.08, 0)], int(n * (e - a) / 11), .28, seed + i) for i, (a, e) in enumerate(zip(X[::2], X[1::2])) if e - a > .2]; blades(b, k.t.grass, [(-.10, 0, 0), (-.10, D, 0)], int(n * D / 11), .32, seed + 1, (-.5, 0, 0))
    for i in range(5): x, q = r.uniform(-.1, w), r.uniform(.14, .26); free(x) and rockform(b, x, -.12 - r.uniform(0, .2), q * .12, q, q * .8, q * .6, k.t.rock, seed + i, 1, 5, .12, low=-.2)
    for i in range(3): y, q = r.uniform(.2, D), r.uniform(.16, .30); rockform(b, -.14 - r.uniform(0, .2), y, q * .12, q, q * .8, q * .6, k.t.rock, seed + 20 + i, 1, 5, .12, low=-.2)
    ferns(b, k, [(-.18, y, 0) for y in r.uniform(.3, D, 3)] + [(x, -.16, 0) for x in r.uniform(.1, w, 4) if free(x)], seed)
    for i in range(5): y = r.uniform(.2, D); leafy(b, k.t.spray, (-.14, y, r.uniform(.10, .22)), (-1., r.normal(0, .4), .8), r.uniform(.18, .30), seed * 3 + i, 7, False)
    for i in range(5): x = r.uniform(.1, w); free(x) and leafy(b, k.t.spray, (x, -.14, r.uniform(.10, .20)), (r.normal(0, .4), -1., .8), r.uniform(.17, .26), seed * 5 + i, 7, False)


def steps(b, k, x0, x1, n, rise=.17, run=.30, deep=-1.2, y=0.):
    for i in range(n): rbox(b, x0 - .08 * (n - 1 - i), x1 + .08 * (n - 1 - i), y - run * (n - i), y + .02, deep, (i + 1) * rise, k.quoin, .02, 'bu')


def closed(b, w, D, z1, m, x0=0.):
    """The two walls nobody sees (they stop the light)."""
    b.quad((w, 0, BASE), (w, D, BASE), (w, D, z1), (w, 0, z1), m); b.quad((w, D, BASE), (x0, D, BASE), (x0, D, z1), (w, D, z1), m)


# ==================================================================================================== konaks
def konak_a():
    """Göz dolma house: dark stone stable below, timber frame filled with river stones above, carved gallery, corn under the eaves, mossy tiles. 9.6 × 7.2 m, 8.2 m high."""
    b = B('konak_a', 901); k = K(901); k.lamps = (2, 5, 8); w, D, g, h = 9.6, 7.2, 2.65, 5.45; fill = M.dolma('dolma_a', .235, seed=1); fr = M.fret('fret_a', '#8a6241', .42, 1, 'mix')
    hs = [slit(b, k, .85, 1.25, .55, .60), gate(b, k, 3.0, .17, 1.7, 2.05), slit(b, k, 5.85, 1.25, .55, .60), slit(b, k, 7.75, 1.25, .55, .60)]; b.wall(0, w, BASE, g, 0, hs, k.stone, .30); quoins(b, k, 0, g)
    with side(b, D): hs = [slit(b, k, 4.75, 1.30, .60, .60)]; b.wall(0, D, BASE, g, 0, hs, k.stone, .30); firewood(b, k, .5, 3.7, 0, 1.45, seed=3)
    z = g; sl, li = z + .92, z + 2.22; W = .80; xs = (.62, 1.72, 4.25, 5.95, 7.15, 8.35); hs = [win(b, k, x, sl, W, li - sl - .05) for x in xs] + [gate(b, k, 2.95, z + .10, .92, 2.0, depth=.13, leaves=1, frame='wood')]; ps = [.08, 1.57, 2.70, 4.02, 5.35, 6.85, 8.03, 9.52]
    frame(b, k, 0, w, z, h, ps, hs, fill, [(0, 2.75, sl - .10), (4.0, w, sl - .10), (0, 2.75, li + .15), (4.0, w, li + .15)], [(5.5, z + .22, 6.75, sl - .16), (8.15, sl - .16, 9.40, z + .22)])
    with side(b, D):
        xs = (.95, 3.05, 5.15); hs = [win(b, k, x, sl, W, li - sl - .05) for x in xs]; frame(b, k, 0, D, z, h, [.08, .72, 1.98, 2.82, 4.08, 4.92, 6.18, 7.12], hs, fill, [(0, D, sl - .10), (0, D, li + .15)], [(6.25, sl - .16, 7.05, z + .24), (.16, z + .24, .70, sl - .16), (2.05, z + .24, 2.75, sl - .16), (4.15, sl - .16, 4.85, z + .24)])
        for i, x in enumerate((2.40, 4.50)): corn(b, k, x, -.42, h - .10, .85, seed=i)
        peppers(b, k, 6.55, -.36, h - .10, .80, 1); peppers(b, k, 6.75, -.36, h - .10, .62, 2); beam(b, (.4, -.42, h - .06), (6.95, -.42, h - .06), .05, .05, k.old)
    gallery(b, k, .28, 5.20, g + .10, h - .16, .98, posts=(.34, 1.95, 3.55, 5.14), fill='sawn', fr=fr, seed=1); [corn(b, k, x, -.80, h - .12, L, seed=i + 7) for i, (x, L) in enumerate(((.95, .80), (1.25, .62), (2.5, .85), (2.85, .7), (4.35, .8)))]; peppers(b, k, 4.75, -.82, h - .12, .8, 3); [tin_pot(b, k, x, -.86, g + .10 + .90, .8, i) for i, x in enumerate((1.4, 3.05, 4.6))]
    for x in (5.55, 6.9, 8.1, 9.4): peppers(b, k, x, -.30, h - .12, .7, int(x * 3)) if x < 6 else corn(b, k, x, -.34, h - .12, .7, seed=int(x * 3)) if x > 9 else None
    lamp(b, k, 3.42, -.50, h - .14, .16)
    P.cloth2(b, lambda u, v: np.array([2.16 + 1.12 * u, -.98 - .075 - .02 * math.sin(u * 6) * (1 - v), g + .10 + .93 - .92 * (1 - v)]), 4, 3, kilim('ka_kilim'), None, .012)
    zr = hip(b, k, 0, w, 0, D, h, .44, k.tile, 1.25, seed=10); chimney(b, k, 6.3, 3.3, h + 1.4, zr + .55); closed(b, w, D, h, k.boards)
    steps(b, k, 2.75, 4.95, 1); sepet(b, k, 5.25, -.42, 0, 1., rot=10); sepet(b, k, 5.80, -.38, 0, .9, True, rot=-20); milkcan(b, k, 2.30, -.30, 0); milkcan(b, k, 1.92, -.34, 0, .85); [rbox(b, x - .05, x + .05, -.50, -.12, 0, .40, k.old, .01) for x in (6.75, 8.65)]; rbox(b, 6.5, 8.9, -.56, -.08, .40, .455, k.old, .012); b.tube([(9.2, -.10, .02), (9.05, -.05, 1.75)], .018, k.old, 5); b.box(9.09, 9.33, -.17, -.10, .0, .10, k.iron)
    foot(b, k, w, D, 9010, skip=((2.6, 5.1),)); b.extras = dict(kind='house', door=3.85, floors=2, wall=w); return b


def konak_b():
    """Mansion of dark cut stone with pale corner stones, rows of white windows, a timber bay on struts in the middle, rusty tin roof. 8.8 × 7 m, 9.3 m high."""
    st = M.dressed('kb_stone', .50, .26, ('#585d5e', '#6b6e6b', '#7a766c', '#494f51', '#878070', '#626764'), '#a59e8d', .016, seed=2, moss=.28); iv = M.ivy(st, lambda q: np.where(q.NG[:, 0] < -.7, 1.02 - .88 * np.hypot((q.y - 6.6) / 2.7, np.maximum(q.z, 0) / 5.6), 0.), 3); b = B('konak_b', 902); k = K(902, stone=st, white='#f1ece0'); k.lamps = (10, 14, 15, 16, 17, 18); k.tinr = M.tin('kb_tin', '#7f857f', .72, 2, wave=.152, sheet=(.91, 1.9), depth=.03); k.quoin = M.dressed('kb_quoin', .9, .5, ('#aaa08c', '#b7ac97', '#9d9483', '#b0a48d'), joint=.006, moss=.14, seed=907, run=.5); k.rim = M.tin('kb_rim', '#6f6a60', .8, 3); k.cap = k.rim; w, D, g, h = 8.8, 7.0, 3.05, 6.15; W, H_ = .82, 1.55
    gz = .52; hs = [win(b, k, x, 1.05, W, H_, trim='stone', rows=4, depth=.16) for x in (.85, 2.15, 6.0, 7.3)] + [gate(b, k, 3.78, gz, 1.25, 2.05, m=M.chest('kb_door', '#6d4a30', .2, 5, paint='#3f6a58', wear=.35))]; b.wall(0, w, BASE, g, 0, hs, st, .20); hs = [win(b, k, x, g + .80, W, H_, trim='stone', rows=4, depth=.16) for x in (.85, 2.15, 6.0, 7.3)]; b.wall(0, w, g, h, 0, hs, st, .20)
    with side(b, D):
        for z in (1.05, g + .80): hs = [win(b, k, x, z, W, H_, trim='stone', rows=4, depth=.16) for x in (.95, 3.05, 5.15)]; b.wall(0, D, BASE if z < 2 else g, g if z < 2 else h, 0, hs, iv, .20)
        for i in range(26): r_ = np.random.default_rng(i + 40); x, z = r_.uniform(.1, 2.5), r_.uniform(.2, 5.2); math.hypot((x - .4) / 2.5, z / 5.4) < .92 and not any(a - .15 < x < a + W + .15 and c - .1 < z < c + H_ + .2 for a in (.95, 3.05) for c in (1.05, g + .80)) and leafy(b, M.spray('kb_ivy_l', '#24481a', '#5f8a34', .115, 3), (x, -.10, z), (r_.normal(0, .35), -1., .35), r_.uniform(.18, .30), i + 7, 8, False)
        rbox(b, -.02, D + .06, -.06, .02, g - .10, g + .06, k.quoin, .015, 'b'); [b.tube([(6.55, -.09, h - .1), (6.55, -.09, .2), (6.55, -.2, .05)], .045, k.rim, 6)]
    rbox(b, -.06, w + .02, -.06, .02, g - .10, g + .06, k.quoin, .015, 'b'); quoins(b, k, -.0, g - .10, h=.33); quoins(b, k, g + .06, h - .02, h=.33); rbox(b, -.05, w, -.07, .02, .18, .40, k.quoin, .02, 'b')
    x0, x1, o, z = 2.95 + .35, 5.85 - .35, 1.0, g + .12                           # the bay
    x0, x1 = 3.22, 5.60; bd = M.planks('kb_board', '#6b4a32', .16, 'v', .5, 21); wh = [win(b, k, x, z + .86, .60, 1.42, y=-o, trim='white', rows=4, depth=.07) for x in (3.40, 4.11, 4.82)]; b.wall(x0, x1, z, h - .10, -o, wh, bd, .07)
    with b.at(x=x0, y=0, rot=-90): b.wall(0, o, z, h - .10, 0, [win(b, k, .22, z + .86, .56, 1.42, trim='white', rows=4, depth=.07)], bd, .07)
    b.quad((x1, -o, z), (x1, 0, z), (x1, 0, h - .1), (x1, -o, h - .1), bd); [rbox(b, x - .06, x + .06, -o - .035, -o + .06, z - .02, h - .10, k.wood, .010, 'tu', 'z') for x in (x0 + .03, x1 - .03)]; rbox(b, x0 - .07, x1 + .07, -o - .07, .02, z - .20, z, k.wood, .014, 'b')
    for x in (x0 + .12, (x0 + x1) / 2, x1 - .12): c = [(x, -.02 - o * .92 * math.sin(a), z - .22 - .95 * (1 - math.cos(a)) * 0 - .95 * math.cos(a)) for a in np.linspace(0, math.pi / 2, 6)]; [beam(b, p, q, .12, .13, k.wood) for p, q in zip(c[:-1], c[1:])]
    fr = M.fret('fret_b', '#8a6241', .34, 2, 'wheel'); b.face(((x0 + .08, -o - .012, z + .10), (x1 - .08, -o - .012, z + .10), (x1 - .08, -o - .012, z + .62), (x0 + .08, -o - .012, z + .62)), fr, ((0, 0), (2.2, 0), (2.2, .34), (0, .34)), .4)
    zr = hip(b, k, 0, w, 0, D, h, .42, k.tinr, 1.10, kind='tin', seed=20); chimney(b, k, 2.6, 3.5, h + 1.3, zr + .75, .66); chimney(b, k, 6.6, 2.7, h + 1.0, zr + .55, .58); closed(b, w, D, h, st)
    steps(b, k, 3.62, 5.20, 3, .173, .32); [b.tube([(x, y, z_) for y, z_ in ((-.02, 1.45), (-1.05, .95), (-1.05, .0))], .018, k.iron, 5) for x in (3.42, 5.42)]; [b.tube([(x, y, .10 + .52 * (1 + y / 1.05)), (x, y, .95 + .5 * (1 + y / 1.05))], .010, k.iron, 4) for x in (3.42, 5.42) for y in (-.85, -.62, -.40, -.18)]
    [tin_pot(b, k, x, -.42 - .3 * i, .52 - .173 * i, .9, i + 1, c) for i, (x, c) in enumerate(((3.62, '#e4392b'), (5.22, '#ef7fa0')))]; tin_pot(b, k, 6.35, -.20, 0, 1.2, 5, '#e58a2c'); tin_pot(b, k, 6.72, -.24, 0, 1.1, 6, '#e4392b'); rbox(b, .75, 2.75, -.55, -.12, .40, .45, k.old, .012); [rbox(b, x, x + .10, -.50, -.16, 0, .40, k.quoin, .01) for x in (.95, 2.45)]
    foot(b, k, w, D, 9020, skip=((3.2, 5.7),)); b.extras = dict(kind='house', door=4.4, floors=2, wall=w); return b


def konak_c():
    """Long dark plank house on a stone stable, gable to the left, gallery over the whole front with washing and an outside stair, tin roof. 10.6 × 6.8 m, 7.6 m high."""
    b = B('konak_c', 903); k = K(903, old='#80644a', board='#5a3e2a'); k.lamps = (2, 7, 9); k.tinr = M.tin('kc_tin', '#7f847d', .72, 5, paint=('#55705f', '#7b3f2d'), share=.24, wave=.152, sheet=(.91, 1.9), depth=.03); k.rim = k.cap = M.tin('kc_rim', '#77736a', .75, 6); w, D, g, h = 10.6, 6.8, 2.05, 4.70; bd = M.planks('kc_wall', '#5d402b', .27, 'u', .6, 31, lap=.0, length=3.4, gap=.010); gb = M.planks('kc_gable', '#6a4b34', .19, 'v', .7, 32, strips=.05); gr = 1.05
    hs = [gate(b, k, 5.0, .02, 1.5, 1.72, frame='wood'), slit(b, k, 2.55, .95, .55, .5), slit(b, k, 8.2, .95, .6, .5)]; b.wall(0, w, BASE, g, 0, hs, k.stone, .28); z = g; sl = z + .90; hs = [win(b, k, x, sl, .80, 1.18, trim='white') for x in (.75, 2.05, 5.15, 7.95, 9.2)] + [gate(b, k, 3.45, z + .06, .95, 1.98, depth=.12, leaves=1, frame='wood'), gate(b, k, 6.55, z + .06, .90, 1.98, depth=.12, leaves=1, frame='wood')]; b.wall(0, w, z, h, 0, hs, bd, .10); [rbox(b, x - .08, x + .08, -.055, .02, z, h, k.wood, .010, 'btu', 'z') for x in (.06, 3.1, 4.75, 6.3, 7.7, w - .06)]
    pit = .56; ym = D / 2
    with side(b, D):
        hs = [slit(b, k, 1.5, .95, .55, .5), slit(b, k, 4.6, .95, .55, .5)]; b.wall(0, D, BASE, g, 0, hs, k.stone, .28); hs = [win(b, k, x, sl, .80, 1.18, trim='white') for x in (.85, 2.45, 5.05)]; b.wall(0, D, z, h, 0, hs, bd, .10); b.face(((0, -.02, h), (D, -.02, h), (ym, -.02, h + ym * pit)), gb)
        [rbox(b, x - .08, x + .08, -.055, .02, z, h, k.wood, .010, 'btu', 'z') for x in (.06, 2.05, 3.6, D - .06)]; rbox(b, -.10, D + .10, -.10, .02, h - .10, h + .10, k.wood, .012, 'b'); rbox(b, -.10, D + .10, -.10, .02, z - .12, z + .10, k.wood, .012, 'b'); win(b, k, ym - .42, h + .42, .84, .80, y=-.10, rows=2, trim='white', depth=.05)
        firewood(b, k, 3.2, 4.35, 0, .85, seed=8); corn(b, k, 1.95, -.35, h - .18, .7, seed=3); corn(b, k, 4.35, -.35, h - .18, .8, seed=4); peppers(b, k, 4.60, -.33, h - .18, .7, 5); beam(b, (.6, -.35, h - .13), (D - .5, -.35, h - .13), .045, .045, k.old); [rbox(b, x - .035, x + .035, -.40, .0, h - .16, h - .10, k.old, .005, 'b', 'y') for x in (.8, 3.4, 6.1)]
        b.tube([(3.0, -.10, h + 1.62), (3.0, -.14, h + 1.62)], .02, k.iron, 4)
    rbox(b, -.10, w + .1, -.10, .02, z - .12, z + .06, k.wood, .012, 'b'); x0, x1 = .06, w - .05; gallery(b, k, x0, x1, g + .06, h - .68, 1.15, posts=(.12, 1.95, 3.9, 5.85, 7.8, 9.0, w - .12), fill='plank', left=False, right=True, open_=(), brackets=False, seed=4)
    for x in (.16, 2.75, 4.88, 6.72, 8.4, w - .16): rbox(b, x - .075, x + .075, -1.15 - .02, -1.0, -1.2, g - .14, k.wood, .012, 'tu', 'z'); rbox(b, x - .17, x + .17, -1.26, -.92, -1.2, .10, k.quoin, .02, 'u')
    lamp(b, k, 3.02, -.62, h - .30, .10)
    st = 8                                                                       # stair along the left end, up to the gallery
    if st:
        for sy in (-1.12, -.22): beam(b, (-2.05, sy, .02), (.02, sy, g + .02), .07, .22, k.wood)
        for i in range(st): zz = (g + .06) * (i + 1) / (st + 1); xx = -2.05 + 2.10 * (i + 1) / (st + 1); rbox(b, xx - .15, xx + .12, -1.14, -.20, zz - .045, zz, k.old, .008, '', 'y')
        for sy in (-1.12,): [rbox(b, x - .04, x + .04, sy - .04, sy + .04, zz, zz + .95, k.old, .008, 'tu', 'z') for x, zz in ((-1.95, .10), (-1.0, 1.02), (-.03, 1.95))]; beam(b, (-2.0, sy, 1.02), (.05, sy, g + .98), .06, .07, k.old); beam(b, (-2.0, sy, .60), (.05, sy, g + .55), .035, .05, k.old)
    wc = [P.cloth('kc_w0', '#f2efe6', '#7f9fc0', 'thin', 9, wash=.4), P.cloth('kc_w1', '#a8322c', '#f1e2c0', 'check', 8), P.cloth('kc_w2', '#3f6fa0', '#ffffff', 'plain'), P.cloth('kc_w3', '#e9d9a8', '#c2502e', 'floral', 7), P.cloth('kc_w4', '#ffffff', '#ffffff', 'plain')]; washing(b, k, (4.0, -1.24, h - .74), (7.7, -1.24, h - .74), ((.13, .62, .80, wc[2], 'shirt'), (.36, .85, 1.0, wc[0], 'sheet'), (.60, .72, .62, wc[1], 'sheet'), (.82, .60, .74, wc[4], 'shirt')), .10, 3); washing(b, k, (.2, -1.24, h - .74), (1.85, -1.24, h - .74), ((.5, 1.0, .85, wc[3], 'sheet'),), .05, 4)
    ze, zr = saddle(b, k, 0, w, 0, D, h + .10, pit, k.tinr, 1.45, 1.05, .8, seed=30); chimney(b, k, 7.6, 3.9, h + 1.2, zr + .7, .6); closed(b, w, D, h, k.boards)
    [corn(b, k, x, -.98, h - .56, L, seed=int(x * 9)) for x, L in ((2.6, .7), (3.05, .6), (8.35, .75))]; [tin_pot(b, k, x, -1.04, g + .96, .8, i, c) for i, (x, c) in enumerate(((2.5, '#e4392b'), (4.6, '#ef7fa0'), (8.4, '#e4392b'), (9.6, '#e58a2c')))]; sepet(b, k, 3.3, -.45, 0, 1.); sepet(b, k, 7.1, -.40, 0, .95, True); milkcan(b, k, 4.55, -.35, 0); [b.tube([(7.65 + .13 * i, -.42, 0), (7.72 + .16 * i, -.05, 1.75)], .017, k.old, 5) for i in range(3)]
    rbox(b, 1.0, 2.35, -.50, -.10, .36, .41, k.old, .01); [rbox(b, x, x + .08, -.46, -.14, 0, .36, k.old, .01) for x in (1.1, 2.15)]; foot(b, k, w, D, 9030, skip=((4.7, 6.8),)); dx = 2.15; b.v = [(x + dx, y, z) for x, y, z in b.v]; b.lights = [(tuple(np.add(l[0], (dx, 0, 0))), tuple(np.add(l[1], (dx, 0, 0))), *l[2:]) for l in b.lights]; b.smoke = [(x + dx, y, z) for x, y, z in b.smoke]; b.extras = dict(kind='house', door=5.75 + dx, floors=2, wall=round(w + dx, 2)); return b


def konak_d():
    """Tall narrow house: stone below, triangles of stone and lime (muska dolma) in the middle, boards above on projecting beams; a lean-to with a tin roof and firewood at its left. 9.0 × 6.4 m, 10 m high."""
    b = B('konak_d', 904); k = K(904, tile='#8c4c38', board='#6b4a33'); k.lamps = (5, 6, 10, 12); k.tinr = M.tin('kd_tin', '#80857f', .85, 8, moss=.35, wave=.152, sheet=(.91, 1.9), depth=.03); k.rim = M.tin('kd_rim', '#6f6a60', .85, 9); xb, w, D, g, h1, h = 2.5, 9.0, 6.4, 2.6, 5.15, 7.65; fill = M.dolma('dolma_d', .30, .036, 4, tri=True, lime='#bdb09a'); X = lambda v: xb + v; W = .76
    hs = [slit(b, k, X(.65), 1.2, .5, .6), gate(b, k, X(2.2), .17, 1.35, 2.0), slit(b, k, X(4.6), 1.2, .55, .6)]; b.wall(xb, w, BASE, g, 0, hs, k.stone, .3); quoins(b, k, 0, g, x=xb); sl = g + .86; hs = [win(b, k, X(v), sl, W, 1.18, trim='white') for v in (.62, 1.98, 3.72, 5.08)]; frame(b, k, xb, w, g, h1, [xb + .08, X(1.68), X(3.10), X(4.78), w - .08], hs, fill, [(xb, w, sl - .10), (xb, w, sl + 1.33)], [])
    o = .42; z2 = h1; bd = M.planks('kd_wall', '#6d4d35', .19, 'v', .6, 41, strips=.045); hs = [win(b, k, X(v), z2 + .85, W, 1.18, y=-o, trim='white') for v in (.50, 1.55, 4.15, 5.20)] + [gate(b, k, X(2.78), z2 + .12, .90, 1.95, y=-o, depth=.10, leaves=1, frame='wood')]; b.wall(xb - o, w, z2, h, -o, hs, bd, .10); rbox(b, xb - o - .06, w + .05, -o - .06, -o + .1, z2 - .06, z2 + .14, k.wood, .012, 'b')
    for x in np.linspace(xb - .2, w - .1, 12): rbox(b, x - .06, x + .06, -o - .16, .05, z2 - .20, z2 - .06, k.wood, .010, 'bt', 'y')
    gallery(b, k, X(2.35), X(4.05), z2 + .04, h - .20, .70, -o, posts=(X(2.40), X(4.0)), fill='sawn', seed=6, brackets=True)
    with side(b, D, xb):
        b.wall(0, D, BASE, g, 0, [], k.stone, .3); hs = [win(b, k, x, sl, W, 1.18, trim='white') for x in (.9, 4.55)]; frame(b, k, 0, D, g, h1, [.08, .72, 1.86, 3.2, 4.38, 5.48, D - .08], hs, fill, [(0, D, sl - .10), (0, D, sl + 1.33)], [])
    with side(b, D, xb - o):
        hs = [win(b, k, x, z2 + .85, W, 1.18, trim='white') for x in (1.0, 2.85, 4.75)]; b.wall(0, D + o, z2, h, 0, hs, bd, .10); rbox(b, 0, D + o + .06, -.06, .06, z2 - .06, z2 + .14, k.wood, .012, 'b'); [rbox(b, x - .06, x + .06, -.12, .5, z2 - .20, z2 - .06, k.wood, .010, 'bt', 'y') for x in np.linspace(.2, D - .1, 9)]; corn(b, k, 2.35, -.34, h - .10, .8, seed=2); corn(b, k, 4.15, -.34, h - .10, .85, seed=5); peppers(b, k, 6.05, -.34, h - .1, .8, 3); beam(b, (.4, -.34, h - .06), (6.4, -.34, h - .06), .05, .05, k.old)
    b.face(((xb - o, D, z2 + .01), (xb, D, z2 + .01), (xb, -o, z2 + .01), (xb - o, -o, z2 + .01)), k.soffit); b.face(((xb - o, 0, z2 + .01), (w, 0, z2 + .01), (w, -o, z2 + .01), (xb - o, -o, z2 + .01)), k.soffit)
    zr = hip(b, k, xb - o, w, -o, D, h, .46, k.tile, 1.0, seed=40); chimney(b, k, X(4.6), 2.9, h + 1.0, zr + .55); closed(b, w, D, h, k.boards, xb)
    # the lean-to
    y0, y1, za, zb = .75, 5.7, 1.95, 2.95; [rbox(b, x - .07, x + .07, y - .07, y + .07, -1., zt - .06, k.wood, .012, 'tu', 'z') for x, zt in ((.10, za), (1.35, za + .5)) for y in (y0, 3.2, y1)]; beam(b, (.10, y0 - .35, za), (.10, y1 + .3, za), .14, .16, k.wood); beam(b, (1.35, y0 - .35, za + .45), (1.35, y1 + .3, za + .45), .12, .12, k.wood); s = (zb - za) / (xb - .10); G = [(xb + .0, y0 - .55, zb + .16), (-.42, y0 - .55, zb + .16 - s * (xb + .42)), (-.42, y1 + .5, zb + .16 - s * (xb + .42)), (xb, y1 + .5, zb + .16)]
    sheet(b, (G[2], G[1], G[0], G[3]), k.tinr, 5, 3, .03, 43); b.face([(p[0], p[1], p[2] - .05) for p in (G[2], G[3], G[0], G[1])], k.soffit); [beam(b, (-.36, y, zb + .02 - s * (xb + .36)), (xb, y, zb + .02), .08, .10, k.wood) for y in np.linspace(y0 - .4, y1 + .35, 7)]; b.face(((-.42, y0 - .55, G[1][2] - .05), (xb, y0 - .55, zb + .11), (xb, y0 - .55, zb + .16), (-.42, y0 - .55, G[1][2])), k.rim)
    with side(b, y1, .28): firewood(b, k, .1, 2.35, 0, 1.55, seed=11); firewood(b, k, 2.65, 4.85, 0, 1.25, seed=12)
    b.box(.3, 2.4, y1 - .2, y1 + .1, -1, 2.0, k.boards, 'bu'); sepet(b, k, .95, .35, 0, 1.); sepet(b, k, 1.55, .5, 0, .9, True); [b.tube([(1.9 + .12 * i, .35, 0), (2.0 + .14 * i, .74, 1.7)], .017, k.old, 5) for i in range(3)]; steps(b, k, X(2.0), X(3.75), 1); milkcan(b, k, X(1.7), -.3, 0); tin_pot(b, k, X(3.95), -.25, 0, 1.2, 4); tin_pot(b, k, X(4.3), -.22, 0, 1.0, 5, '#ef7fa0'); rockform(b, .4, .1, .1, .3, .25, .2, k.t.rock, 5, 1, 9, .1, low=-.3)
    with b.at(x=xb): foot(b, k, w - xb, .6, 9040, skip=((1.9, 3.9),))
    blades(b, k.t.grass, [(-.1, .3, 0), (-.1, D, 0)], 60, .32, 77, (-.5, 0, 0)); ferns(b, k, [(-.15, 1.4, 0), (-.2, 3.1, 0), (.2, .2, 0)], 78); b.extras = dict(kind='house', door=X(2.9), floors=3, wall=w); return b


# ==================================================================================================== huts of the high pasture
def lattice(b, m, x0, x1, z0, z1, y, step_=.150, w=.034, d=.014):
    """Panel of crossing laths in the plane y, seen from the front: two layers, the second a little behind the first."""
    H_ = z1 - z0; n = int((x1 - x0 + H_) / step_) + 1; hw = w * .7071; o = float(b.r.uniform(0, 20))
    for s, yy in ((1, y), (-1, y + d)):
        for i in range(n):
            c = (x0 - H_ if s > 0 else x0) + (i + .5) * step_; t0, t1 = (max(0., x0 - c + hw), min(H_, x1 - c - hw)) if s > 0 else (max(0., c - x1 + hw), min(H_, c - x0 - hw))
            if t1 - t0 < .05: continue
            a, e = (c + s * t0, z0 + t0), (c + s * t1, z0 + t1); L = (t1 - t0) * 1.414; u = o + i * .37; b.face(((a[0] - hw, yy, a[1]), (a[0] + hw, yy, a[1]), (e[0] + hw, yy, e[1]), (e[0] - hw, yy, e[1])), m, ((u, 0), (u, w), (u + L, w), (u + L, 0)), float(b.r.random()))


def crossed(b, m, p, q, z, h, bays, w=.05):
    """Rail of a terrace from p to q (outside to the right of the way … towards the street): posts, two rails, a cross of laths in every bay."""
    M4, L = P.frame((*p, z), (*q, z))
    with b.at(m=M4):
        rbox(b, 0, L, -.05, .05, h - .06, h, m, .010, 'lr'); rbox(b, 0, L, -.03, .03, .10, .16, m, .006, 'lr'); s = L / bays; z0, z1 = .16, h - .06
        for i in range(bays + 1): x = min(max(i * s, .04), L - .04); rbox(b, x - .04, x + .04, -.04, .04, 0, z1, m, .008, 'tu', 'z')
        for i in range(bays):
            a, e = i * s + .04, (i + 1) * s - .04; k = w * .5 * math.hypot(e - a, z1 - z0) / (e - a)
            for (za, ze), y in (((z0, z1), -.018), ((z1, z0), -.004)): b.face(((a, y, za - k), (e, y, ze - k), (e, y, ze + k), (a, y, za + k)), m, ((0, 0), (e - a, 0), (e - a, w), (0, w)))


def canti(b, k, x, y, z0, z1, h=.26, L=.24, m=None, seed=0):
    """Corner of a plank house: the ends of the boards cross and stick out."""
    n = round((z1 - z0) / h); h = (z1 - z0) / n; r = np.random.default_rng(seed); m = m or k.old
    for i in range(n): z = z0 + i * h; e = L * r.uniform(.8, 1.1); (rbox(b, x - e, x + .02, y - .035, y + .045, z + .015, z + h - .015, m, .006, 'r', 'x', end=k.t.end) if i % 2 else rbox(b, x - .035, x + .045, y - e, y + .02, z + .015, z + h - .015, m, .006, 'b', 'y', end=k.t.end))


def hut_yayla_a():
    """Low hut of heavy planks on a dry stone wall, shingles held down by poles and stones, a covered porch. 7.4 × 5 m, 4 m high."""
    b = B('hut_yayla_a', 911); k = K(911, wood='#75553b', old='#8d7356', board='#6b4d35'); w, D, g, h = 7.4, 5.0, .75, 2.55; bd = M.planks('ya_wall', '#6f5038', .26, 'u', .75, 51, lap=0., length=4.6, gap=.012); rf = M.hartama('ya_roof', '#8b7f70', seed=1, moss=.55); pit = .52; k.lamps = (1, 4)
    b.wall(0, w, BASE, g, 0, [(2.55, 3.55, .10, g)], k.stone, .3); hs = [win(b, k, .75, 1.25, .62, .72, rows=2, trim='wood'), (2.55, 3.55, g, 2.05), win(b, k, 4.55, 1.25, .62, .72, rows=2, trim='wood'), win(b, k, 6.05, 1.25, .62, .72, rows=2, trim='wood')]; gate(b, k, 2.55, .10, 1.0, 1.95, depth=.16, leaves=1, frame='wood'); b.wall(0, w, g, h, 0, hs, bd, .10)
    with side(b, D): b.wall(0, D, BASE, g, 0, [], k.stone, .3); hs = [win(b, k, 3.2, 1.25, .62, .72, rows=2, trim='wood')]; b.wall(0, D, g, h, 0, hs, bd, .10); b.face(((0, 0, h), (D, 0, h), (D / 2, 0, h + D / 2 * pit)), M.planks('ya_gab', '#6f5038', .22, 'v', .8, 52, gap=.02)); rbox(b, -.05, D + .05, -.07, .02, h - .10, h + .08, k.wood, .012, 'b'); firewood(b, k, .5, 2.7, 0, 1.0, seed=21, d=.40); b.box(D / 2 - .22, D / 2 + .22, -.01, .02, h + .45, h + .80, k.hole, 'b')
    canti(b, k, 0, 0, g, h, .26, .22, seed=1); [rbox(b, x - .05, x + .05, -.05, .02, g, h, k.wood, .008, 'btu', 'z') for x in (3.62 + .1, w - .05)]; ze, zr = saddle(b, k, 0, w, 0, D, h + .05, pit, rf, 1.25, .75, .6, kind='wood', seed=50, cap=k.old, amp=.05); s = pit
    for j, v in enumerate((.35, 1.35, 2.45)):                                    # poles with stones on the roof
        y = -1.25 + v * .89; z = ze + v * .89 * s + .06; tubes(b, (-.95, y, z), (w + .75, y, z + .02), .045, .038, k.t.pole, k.t.end, 6); r = np.random.default_rng(j)
        for i in range(6): x = -.3 + (w + .2) * (i + r.uniform(.1, .7)) / 6; q = r.uniform(.15, .24); rockform(b, x, y + .16, z + q * .25 + .06, q, q * .8, q * .55, k.t.rock, 500 + j * 9 + i, 1, 10, .1, low=-99)
    [rbox(b, x - .06, x + .06, -1.08, -.96, -.6, ze + .10, k.wood, .012, 'tu', 'z') for x in (.0, 2.2, 3.95, w)]; rbox(b, -.4, w + .3, -1.09, -.95, ze + .02, ze + .16, k.wood, .012); b.box(-.05, w, -1.15, 0, BASE, .08, k.stone, 'bu')
    for a, e in ((.05, 2.15), (4.0, w - .05)): [tubes(b, (a, -1.02, z), (e, -1.02, z), .035, .03, k.t.pole, k.t.end, 6) for z in (.50, .85)]
    lamp(b, k, 3.05, -.52, h - .23, .06); milkcan(b, k, 1.7, -.35, .08); milkcan(b, k, 1.32, -.30, .08, .9); milkcan(b, k, 1.95, -.72, .08, .8); rbox(b, 4.6, 6.4, -.48, -.08, .42, .47, k.old, .01); [rbox(b, x, x + .08, -.44, -.12, .08, .42, k.old, .01) for x in (4.75, 6.15)]; b.lathe([(.18, 0), (.24, .10), (.23, .11), (.0, .04)], P.plain('kd_copper', '#a85f38', .25, 2., vary=.2), 12, 5.3, -.28, .47); chimney(b, k, 5.2, 3.1, h + .6, zr + .45, .5)
    foot(b, k, w, D, 9110, 80, skip=((2.4, 3.7),)); blades(b, k.t.grass, [(-.1, -1.2, 0), (w, -1.2, 0)], 80, .3, 91); b.extras = dict(kind='house', door=3.05, floors=1, wall=w); return b


def hut_yayla_b():
    """Small stone hut with a plank gable, flat stones on its roof, half sunk into the meadow. 5.8 × 4.6 m, 3.6 m high."""
    b = B('hut_yayla_b', 912); k = K(912, wood='#75553b', old='#8d7356'); k.lamps = (3,); st = M.rubble('yb_stone', .34, ('#6d706b', '#7f7e74', '#8d8678', '#5c605d', '#979081'), moss=.55, seed=7); k.stone = st; w, D, h = 5.8, 4.6, 2.05; rf = M.hartama('yb_roof', '#7d7263', .19, .42, 3, moss=.75); pit = .50; hs = [win(b, k, .85, .95, .55, .60, rows=2, depth=.20), gate(b, k, 2.35, .02, .95, 1.75, depth=.20, leaves=1, frame='wood'), win(b, k, 4.2, .95, .55, .60, rows=2, depth=.20)]; b.wall(0, w, BASE, h, 0, hs, st, .22)
    with side(b, D): b.wall(0, D, BASE, h, 0, [win(b, k, 2.0, .95, .55, .60, rows=2, depth=.20)], st, .22); b.face(((0, -.01, h), (D, -.01, h), (D / 2, -.01, h + D / 2 * pit)), M.planks('yb_gab', '#725339', .21, 'v', .85, 55, gap=.02)); rbox(b, -.05, D + .05, -.08, .02, h - .10, h + .08, k.wood, .012, 'b')
    ze, zr = saddle(b, k, 0, w, 0, D, h + .05, pit, rf, .95, .60, .5, kind='wood', seed=60, cap=k.old, amp=.07); r = np.random.default_rng(6)
    for j in range(3):
        for i in range(6): v = .30 + j * .92 + r.uniform(-.15, .15); y = -.95 + v * .90; q = r.uniform(.17, .30); rockform(b, -.4 + (w + .8) * (i + r.uniform(.2, .8)) / 6, y, ze + v * .90 * pit + .05 + q * .10, q, q * .85, q * .34, k.t.rock, 600 + j * 9 + i, 1, 10, .1, low=-99)
    b.tube([(4.4, 2.9, h + .5), (4.4, 2.9, zr + .5)], .085, k.iron, 8); b.lathe([(.17, .0), (.02, .14)], k.iron, 8, 4.4, 2.9, zr + .56); milkcan(b, k, 1.95, -.28, 0); milkcan(b, k, 3.65, -.26, 0, .85); sepet(b, k, 5.2, -.36, 0, .9); rbox(b, .55, 1.65, -.42, -.10, .30, .35, k.old, .01); [rockform(b, x, -.26, .14, .16, .14, .17, k.t.rock, 90 + int(x * 9), 1, 9, .1, low=-9) for x in (.7, 1.5)]
    foot(b, k, w, D, 9120, 110, skip=((2.2, 3.5),)); b.extras = dict(kind='house', door=2.8, floors=1, wall=w); return b


# ==================================================================================================== granary
def serender():
    """Granary on six posts; round wooden discs keep the mice away. Gallery with a lattice of crossing laths, corn drying under the eaves, ladder. 4.5 × 4.5 m, 6.1 m high, centre at the origin."""
    b = B('serender', 921); k = K(921, wood='#6a4a33', old='#745b45', board='#64462f'); rf = M.hartama('se_roof', '#877b6c', seed=5, moss=.6); H0 = 2.45; z = H0 + .42; zt = z + 1.92; hw = 1.55; go = 2.22; dk = M.chest('se_disc', '#8d7253', .85, 63, moss=.30)
    for x in (-1.45, 0, 1.45):
        for y in (-1.35, 1.35):
            b.lathe([(.185, -1.6), (.170, .5), (.120, H0 + .02)], k.wood, 7, x, y, 0); rockform(b, x, y, .05, .30, .28, .16, k.t.rock, int(x * 5 + y * 3) + 60, 1, 7, .1, low=-.2)
            with b.at(x=x, y=y): P.turn(b, [(.12, H0 - .10), (.50, H0 - .065), (.55, H0 - .025), (.55, H0 + .050), (.10, H0 + .09)], dk, 12)
    for y in (-1.35, 1.35): rbox(b, -go - .14, go + .14, y - .11, y + .11, H0 + .08, H0 + .29, k.wood, .014, end=k.t.end)
    for x in (-1.9, -1.1, -.35, .35, 1.1, 1.9): rbox(b, x - .07, x + .07, -go - .10, go + .10, H0 + .29, H0 + .37, k.wood, .010, 't', 'y', end=k.t.end)
    b.quad((-go, -go, z), (go, -go, z), (go, go, z), (-go, go, z), k.lying); b.quad((-go, go, z - .05), (go, go, z - .05), (go, -go, z - .05), (-go, -go, z - .05), k.boards); rbox(b, -go - .03, go + .03, -go - .03, -go + .03, z - .07, z + .01, k.old, .01, 'b'); rbox(b, -go - .03, -go + .03, -go, go, z - .07, z + .01, k.old, .01, 'r', 'y')
    slat = M.planks('se_slat', '#6b4b34', .23, 'u', .6, 61, gap=.012, length=3.3)
    for rot in (0, -90, 90, 180):
        with b.at(rot=rot):
            front, seen = rot == 0, rot in (0, -90); hs = [gate(b, k, -.42, z + .04, .84, 1.55, y=-hw, depth=.08, leaves=1, frame='wood')] if front else []; b.wall(-hw, hw, z, zt, -hw, hs, slat if seen else k.dark, .08)
            if seen: rbox(b, hw - .07, hw + .07, -hw - .05, -hw + .05, z, zt, k.wood, .010, 'tub', 'z'); [b.quad((x - .028, -hw - .006, z + 1.12), (x + .028, -hw - .006, z + 1.12), (x + .028, -hw - .006, z + 1.44), (x - .028, -hw - .006, z + 1.44), k.hole) for x in ((-1.18, -1.02, .98, 1.14) if front else (-.92, -.76, .70, .86))]
            for x in (-go + .05, -.76, .76): rbox(b, x - .05, x + .05, -go, -go + .10, z, zt, k.old, .010, 'tu', 'z'); seen and [b.face(((x + s * .05, -go + .02, zt - .40), (x + s * .09, -go + .02, zt - .22), (x + s * .19, -go + .02, zt - .09), (x + s * .40, -go + .02, zt - .01), (x + s * .05, -go + .02, zt - .01))[::s], k.old) for s in (-1, 1) if -go < x + s * .3 < go]
            for a, e in (((-go + .1, -.71), (.81, go)) if front else ((-go + .1, go),)):
                rbox(b, a, e, -go, -go + .09, z + .76, z + .82, k.old, .010, 'lr'); rbox(b, a, e, -go + .015, -go + .075, z + .09, z + .15, k.old, .006, 'lr'); seen and lattice(b, k.old, a, e, z + .15, z + .76, -go + .03)
            rbox(b, -go, go, -go - .01, -go + .10, zt - .02, zt + .12, k.old, .010, 'b')
    canti(b, k, -hw, -hw, z, zt, .23, .20, seed=4); b.quad((-hw, -hw, zt - .02), (hw, -hw, zt - .02), (hw, hw, zt - .02), (-hw, hw, zt - .02), k.dark); hip(b, k, -go + .1, go - .1, -go + .1, go - .1, zt + .12, .58, rf, .55, .12, 'wood', .5, seed=70, cap=k.old)
    r = np.random.default_rng(4); [corn(b, k, x, -go + .20, zt - .03, r.uniform(.62, .88), seed=i) for i, x in enumerate((-1.80, -1.40, 1.25, 1.70))]; [corn(b, k, -go + .20, y, zt - .03, r.uniform(.62, .88), seed=i + 20) for i, y in enumerate((-1.65, -1.20, .05, .50, 1.35, 1.75))]; peppers(b, k, -1.02, -go + .18, zt - .03, .75, 1); peppers(b, k, .98, -go + .18, zt - .03, .80, 2); peppers(b, k, -go + .18, -.35, zt - .03, .75, 3)
    for x in (-.24, .24): beam(b, (x, -go - 1.10, -.25), (x, -go - .04, z + .75), .06, .09, k.wood)      # ladder
    for i in range(9): t = .13 + i * .083; b.tube([(-.24, -go - 1.10 + 1.06 * t, -.25 + (z + 1.0) * t), (.24, -go - 1.10 + 1.06 * t, -.25 + (z + 1.0) * t)], .024, k.t.pole, 4)
    sepet(b, k, -.75, -1.9, 0, 1., rot=20); sepet(b, k, .95, -1.75, 0, .95, True); [beam(b, (-1.4 + .1 * i, -1.62, 0), (-1.42 + .12 * i, -1.42, 1.7), .032, .032, k.old, skip='bu') for i in range(2)]
    with b.at(y=.9): firewood(b, k, -1.2, 1.15, 0, 1.1, 0., seed=31)
    ferns(b, k, [(-1.9, -1.6, 0), (-1.8, 1.2, 0), (1.9, -1.6, 0), (-1.7, .1, 0)], 7, .42, 6, 4); blades(b, k.t.grass, [(-2.1, -1.7, 0), (2.1, -1.7, 0)], 60, .3, 5); blades(b, k.t.grass, [(-1.8, -1.8, 0), (-1.8, 1.8, 0)], 50, .3, 6, (-.5, 0, 0)); b.extras = dict(kind='large'); return b


# ==================================================================================================== tea
def sack(b, k, x, y, z, rx, ry, rz, m=None, seed=0, tie=True, rot=0.):
    """Full sack with a tied neck (uv: turns, height 0..1); rz: half its height."""
    m = m or k.t.jute; q = np.random.default_rng(seed); n = 9; ph = q.uniform(0, 6, 4); T_ = ((.0, .66), (.10, .93), (.40, 1.0), (.72, .88), (.92, .46), (1.0, .17), (1.10, .33)) if tie else ((.0, .66), (.10, .93), (.42, 1.0), (.74, .86), (.96, .42), (1.0, .10)); H_ = 1.80 * rz; lx, ly = q.uniform(-.10, .10, 2)
    with b.at(x=x, y=y, z=z, rot=rot):
        g = lambda i, h, w: (lambda a, s: (rx * s * math.cos(a) + lx * h * h * rx * 2, ry * s * math.sin(a) + ly * h * h * ry * 2, H_ * h))(TAU * i / n, w * (1 + .07 * math.sin(2 * TAU * i / n + ph[0]) + .06 * math.sin(3 * TAU * i / n + ph[1] + h * 3) + (.10 * math.sin(4 * TAU * i / n + ph[2]) if h > 1 else 0))); sid = b._sid(); rn = float(q.random())
        for (h0, w0), (h1, w1) in zip(T_[:-1], T_[1:]):
            for i in range(n): b.face((g(i, h0, w0), g(i + 1, h0, w0), g(i + 1, h1, w1), g(i, h1, w1)), m, ((i / n, h0), ((i + 1) / n, h0), ((i + 1) / n, h1), (i / n, h1)), rn, False, sid)
        if tie: b.face([g(i, 1.08, .30) for i in range(n)], k.dark, None, .1); r_ = .19; [b.quad(*[(rx * r_ * math.cos(a) + lx * rx * 2, ry * r_ * math.sin(a) + ly * ry * 2, H_ * (1.0 + e)) for a, e in ((TAU * i / 6, -.028), (TAU * (i + 1) / 6, -.028), (TAU * (i + 1) / 6, .012), (TAU * i / 6, .012))], k.t.rope) for i in range(6)]


def bohca(b, x, y, z, r, m, seed=0):
    """Bundle: a square cloth full of tea leaves, its four corners tied on top (uv in metres)."""
    q = np.random.default_rng(seed); n = 10; ph = q.uniform(0, 6, 4); T_ = ((.0, .55), (.10, .90), (.42, 1.0), (.78, .82), (1.02, .40), (1.12, .12)); g = lambda i, h, k: (lambda a, w: (x + r * w * math.cos(a), y + r * .94 * w * math.sin(a), z + r * 1.12 * h))(TAU * i / n, k * (1 + .07 * math.sin(3 * TAU * i / n + ph[0]) + .06 * math.sin(5 * TAU * i / n + ph[1]) * h)); sid = b._sid(); L = TAU * r; rn = float(q.random())
    for (h0, k0), (h1, k1) in zip(T_[:-1], T_[1:]):
        for i in range(n): b.face((g(i, h0, k0), g(i + 1, h0, k0), g(i + 1, h1, k1), g(i, h1, k1)), m, ((L * i / n, r * h0 * 1.5), (L * (i + 1) / n, r * h0 * 1.5), (L * (i + 1) / n, r * h1 * 1.5), (L * i / n, r * h1 * 1.5)), rn, False, sid)
    top = np.array([x, y, z + r * 1.24])
    for i in range(4):
        a = TAU * i / 4 + ph[2]; d, s = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0]); w = top + d * r * q.uniform(.45, .62) + (0, 0, r * q.uniform(-.02, .26)); e = (top - d * .03 * r - s * .10 * r, top - d * .03 * r + s * .10 * r, w + s * .10 * r, w - s * .16 * r)
        b.face(e, m, ((0, 0), (.2 * r, 0), (.26 * r, .6 * r), (0, .6 * r)), rn); b.face(e[::-1], m, ((0, .6 * r), (.26 * r, .6 * r), (.2 * r, 0), (0, 0)), rn)


def heap(b, k, x, y, z, rx, ry, h, seed=0, n=14, m=5):
    """Heap of tea leaves, rounded and lumpy, with loose shoots standing out of it."""
    r = np.random.default_rng(seed); ph = r.uniform(0, 6, 4); f = lambda a, t: (x + rx * t * math.cos(a) * (1 + .09 * math.sin(3 * a + ph[0]) + .05 * math.sin(5 * a + ph[3])), y + ry * t * math.sin(a) * (1 + .09 * math.sin(2 * a + ph[1])), z + h * (1 - t ** 1.55) * (1 + t * (.16 * math.sin(2 * a + ph[2]) + .10 * math.sin(5 * a + ph[0]))) if t < 1 else z - .01); sid = b._sid(); T_ = [0, .26, .54, .80, 1.0]
    for j in range(len(T_) - 1):
        for i in range(n):
            a, c = TAU * i / n, TAU * (i + 1) / n; q = (f(a, T_[j + 1]), f(c, T_[j + 1]), f(c, T_[j]), f(a, T_[j])); b.face(q[:3] if j == 0 else q, k.t.tea, None, .5, False, sid)
    for i in range(int(42 * rx) + 6):                                            # loose shoots: two leaves and a bud, turned to the rider's side
        a, t = r.uniform(0, TAU), r.uniform(0, .98) ** .6; p = np.array(f(a, t)); d = np.array([math.cos(a) * .55 + r.normal(0, .3), math.sin(a) * .55 + r.normal(0, .3), 1.]); d /= np.linalg.norm(d); s = np.cross(d, (r.normal() * .6 - .5, r.normal() * .6 - .8, .1)); s /= np.linalg.norm(s); l = r.uniform(.07, .12); w = l * .24; q = (p - s * .004, p + d * l * .5 + s * w, p + d * l, p + d * l * .5 - s * w); nrm = np.cross(q[1] - q[0], q[2] - q[0]); q = q if nrm @ (-.5, -.8, .25) > 0 else q[::-1]; b.face(q, k.leaf, ((.5, 0), (1, .5), (.5, 1), (0, .5)))


def lamp(b, k, x, y, z, drop=.30, power=1.2, s=1.):
    """Bulb under an enamelled shade that hangs from (x, y, z) and burns: the day is grey and wet."""
    if not hasattr(k, 'bulb'): k.bulb = S.flat('kd_bulb', '#ffcb7e', .7, .02, emit=1.25, dirt=0); k.shade = P.plain('kd_shade', '#41604f', .64, .3, vary=.2, dirt=.6); k.shin = P.plain('kd_shin', '#d9d2bf', .7, .1, vary=.1, dirt=.3)
    zl = z - drop - .11; b.tube([(x, y, z), (x, y, zl + .10)], .008, k.iron, 3); b.lathe([(.15 * s, 0), (.065 * s, .06), (.022, .12)], k.shade, 8, x, y, zl); b.lathe([(.022, .115), (.06 * s, .054), (.147 * s, 0)], k.shin, 8, x, y, zl); b.lathe([(0, -.075), (.034, -.045), (.024, .02)], k.bulb, 5, x, y, zl + .015); b.light(x, y, zl - .09, '#ffbe78', power, .05)


def bulbs(b, k, nodes, step_=.52, sag=.20, power=.5):
    """Chain of small lamps from node to node; every third one also lights what is around it."""
    k.bulb = getattr(k, 'bulb', None) or S.flat('kd_bulb', '#ffcb7e', .7, .02, emit=1.25, dirt=0)
    j = 0
    for A, E in zip(nodes[:-1], nodes[1:]):
        A, E = np.array(A, float), np.array(E, float); l = np.linalg.norm(E - A); n = max(2, round(l / step_)); f = lambda t: A + (E - A) * t - (0, 0, sag * 4 * t * (1 - t)); b.tube([f(t) for t in np.linspace(0, 1, 7)], .007, k.iron, 3)
        for i in range(n):
            p = f((i + .5) / n); b.lathe([(0, -.115), (.034, -.070), (.020, -.02)], k.bulb, 5, *p); j += 1
            if j % 4 == 1: b.light(p[0] + .10, p[1] + .10, p[2] - .42, '#ffbe78', power, .08)


def signboard(b, k, x0, x1, z0, z1, y, text, bg='#2f5a3c', fg=CREAM, px=230, size=.62, frame_=True, name='sg', sub=None):
    """Hand-painted board: lettering on worn paint, wooden frame."""
    im = canvas(int((x1 - x0) * px), int((z1 - z0) * px), None); W, H_ = im.size; write(im, text, (W * .5, H_ * (.5 if not sub else .40)), int(H_ * size), fg, 'BarlowCondensed-700', spacing=int(H_ * .035), max_width=int(W * .90)); sub and write(im, sub, (W * .5, H_ * .79), int(H_ * .20), fg, 'BarlowCondensed-600', spacing=4, max_width=int(W * .8)); m = M.wet(painted('kd_' + name, im, bg, .20, .32, 5), .7, .6); b.quad((x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1), m)
    if frame_: f = .07; [rbox(b, a, e, y - .035, y + .035, c, g, k.old, .008) for a, e, c, g in ((x0 - f, x1 + f, z0 - f, z0), (x0 - f, x1 + f, z1, z1 + f))]; [rbox(b, a, e, y - .035, y + .035, z0, z1, k.old, .008, 'tu', 'z') for a, e in ((x0 - f, x0), (x1, x1 + f))]
    b.quad((x1, y + .03, z0), (x0, y + .03, z0), (x0, y + .03, z1), (x1, y + .03, z1), k.dark)


def tea_station():
    """Open hall where the pickers bring the tea: posts, tin roof, platform scale and hanging scale, heaps of leaves, sacks and cloth bundles. 8.6 × 5.4 m, 4.6 m high."""
    b = B('tea_station', 931); k = K(931, wood='#7a5a3e', old='#8a6e52'); tr = M.tin('ts_tin', '#80857f', .68, 11, paint=('#4a6f5c',), share=.22, wave=.152, sheet=(.91, 1.9), depth=.03); k.rim = k.cap = M.tin('ts_rim', '#7b7b72', .7, 12); w, D, h, fz = 8.6, 5.4, 3.05, .42; con = M.wet(S.concrete('ts_con', '#a19c8e', stain=.7, seed=3), 1., .6, .30, 4); pit = .36
    b.box(0, w, 0, D, BASE, fz - .15, k.stone, 'brtu'); b.box(-.06, w + .02, -.06, D, fz - .15, fz, con, 'bru'); inn = M.dull(M.planks('ts_back', '#7d6a50', .21, 'v', .55, 71, paint='#aeb8a2', wear=.10)); b.quad((0, D - .12, fz), (w, D - .12, fz), (w, D - .12, h), (0, D - .12, h), inn); b.quad((w - .1, 0, fz), (w - .1, D, fz), (w - .1, D, h), (w - .1, 0, h), k.boards); b.quad((w - .12, D, fz), (w - .12, 0, fz), (w - .12, 0, h), (w - .12, D, h), inn)
    ps = (.12, 2.9, 5.7, w - .12)
    for y in (.12, D - .2):
        for x in ps: rbox(b, x - .085, x + .085, y - .085, y + .085, fz, h, k.wood, .014, 'tu', 'z'); y < 1 and [beam(b, (x, y, h - .75), (x + s * .62, y, h - .06), .08, .10, k.wood) for s in (-1, 1) if 0 < x + s * .6 < w]; y < 1 and rbox(b, x - .14, x + .14, y - .14, y + .14, fz, fz + .10, con, .012, 'u')
        rbox(b, -.15, w + .15, y - .09, y + .09, h - .02, h + .18, k.wood, .012)
    for x in ps: rbox(b, x - .07, x + .07, -.1, D + .1, h + .02, h + .16, k.wood, .010, '', 'y'); beam(b, (x, D / 2, h + .1), (x, D / 2, h + D / 2 * pit), .10, .10, k.wood); [beam(b, (x, D / 2, h + .30), (x, D / 2 + s * 1.3, h + .12 + 1.4 * pit), .07, .08, k.wood) for s in (-1, 1)]
    with side(b, D): [rbox(b, .3, D - 1.9, -.04, .02, fz + z, fz + z + .11, k.old, .008) for z in (.25, .55, .85)]; signboard(b, k, .75, D - .75, h + .04, h + .72, -.72, 'ÇAY ALIM YERİ', name='ts1', size=.66)
    ze, zr = saddle(b, k, 0, w, 0, D, h + .18, pit, tr, 1.15, .95, .7, seed=80); signboard(b, k, 2.2, 6.4, ze - .62, ze - .02, -1.06, 'ÇAY ALIM YERİ', name='ts2', size=.70); [beam(b, (x, -1.06, ze - .02), (x, -1.06, ze + .1), .03, .03, k.iron) for x in (2.6, 6.0)]
    heap(b, k, 2.35, 2.05, fz, 1.55, 1.42, 1.02, 1, 16); heap(b, k, 5.0, 3.9, fz, 1.35, 1.05, .82, 2, 13); heap(b, k, 7.2, 3.8, fz, 1.10, 1.0, .78, 3, 12)
    enam = P.plain('ts_enamel', '#3d6f8c', .3, .6, .4, vary=.12, dirt=.7); ir = k.iron    # platform scale
    rbox(b, 4.25, 5.35, .55, 1.45, fz + .05, fz + .20, ir, .015); rbox(b, 4.30, 5.30, .60, 1.40, fz + .20, fz + .225, k.old, .006); rbox(b, 5.22, 5.36, .92, 1.08, fz + .20, fz + 1.25, enam, .015); rbox(b, 4.72, 5.45, .90, 1.10, fz + 1.22, fz + 1.34, enam, .02); b.box(4.76, 5.30, .885, .90, fz + 1.255, fz + 1.305, P.shine('ts_brass', '#c89a4a', .25, 5., .3), 'b'); rbox(b, 4.95, 5.02, .87, .93, fz + 1.235, fz + 1.325, ir, .005)
    sack(b, k, 4.78, 1.0, fz + .22, .32, .28, .36, None, 5); hx, hy, hz = 3.35, .35, h - .02; b.tube([(hx, hy, hz), (hx, hy, hz - .42)], .010, ir, 4)      # hanging scale with its round face
    with b.at(x=hx, y=hy, z=hz - .60, rot=-38): b.tube([(0, -.05, 0), (0, .05, 0)], .20, enam, 14, True); im = canvas(300, 300, '#f3efe2'); d_ = ImageDraw.Draw(im); [d_.line([150 + 118 * math.cos(a), 150 + 118 * math.sin(a), 150 + (138 if i % 5 else 146) * math.cos(a), 150 + (138 if i % 5 else 146) * math.sin(a)], fill='#22262a', width=3 if i % 5 else 6) for i, a in enumerate(np.linspace(0, TAU, 51)[:-1])]; d_.line([150, 170, 205, 60], fill='#b3261c', width=9); write(im, 'KG', (150, 215), 50, '#22262a', 'BarlowCondensed-700'); b.face([(.175 * math.cos(a), -.053, .175 * math.sin(a)) for a in np.arange(14) * TAU / 14], S.printed('ts_dial', np.dstack([C_(im), np.ones((300, 300), np.float32)]), .15, .25), [(.5 + .5 * math.cos(a), .5 + .5 * math.sin(a)) for a in np.arange(14) * TAU / 14])
    b.tube([(hx, hy, hz - .80), (hx, hy, hz - 1.05)], .008, ir, 4); cl = [M.check(f'ts_c{i}', a, c, n_, i, p) for i, (a, c, p, n_) in enumerate((('#a8342a', '#e2d5b8', 'check', .085), ('#35597a', '#ded6c4', 'flower', .075), ('#93332c', '#e0d2b0', 'flower', .085), ('#587a4e', '#e0d8c2', 'check', .07)))]
    [bohca(b, *p) for p in ((hx, hy, hz - 1.62, .40, cl[0], 7), (.62, .60, fz, .44, cl[1], 8), (1.52, .42, fz, .38, cl[2], 9), (.60, 1.58, fz, .42, cl[3], 10), (.66, 4.0, fz, .44, cl[0], 11), (6.35, .72, fz, .40, cl[3], 12))]; [sack(b, k, x, y, fz + z, .30, .26, .38, None, i, True, i * 40) for i, (x, y, z) in enumerate(((7.05, .75, 0), (7.68, .90, 0), (6.75, 1.45, 0), (7.38, 1.50, 0), (8.05, 1.55, 0)))]
    lamp(b, k, 2.9, 1.25, h + .02, .30, 1.8); lamp(b, k, 5.7, 1.75, h + .02, .30, 1.8)
    sepet(b, k, 2.55, .52, fz, 1., True); sepet(b, k, 5.9, -.35, 0, 1., rot=30); sepet(b, k, 6.45, -.42, 0, .95, True)
    steps(b, k, 3.6, 5.2, 2, .14, .30); foot(b, k, w, D, 9310, 55, skip=((3.4, 5.5), (5.6, 6.8))); b.extras = dict(kind='house', door=4.4, floors=1, wall=w); return b


def C_(im): from look import lin; return lin(np.asarray(im.convert('RGB'), np.float32) / 255)


def glass_tea(b, k, x, y, z):
    """Small waisted tea glass on its saucer."""
    if not hasattr(k, 'tea_'): k.tea_ = P.plain('kd_tea', '#a8280e', .06, .9, 1., vary=.1, dirt=0., emit=.10); k.dish = P.plain('kd_dish', '#f3efe6', .2, .6, .6, dirt=.2)
    b.face([(x + .062 * math.cos(a), y + .062 * math.sin(a), z + .010) for a in np.arange(7) * TAU / 7], k.dish); b.lathe([(.024, .010), (.020, .050), (.031, .095), (.0, .092)], k.tea_, 5, x, y, z)


def stool(b, k, x, y, z, s=1., seat=None):
    """Low stool with a seat of plaited straw."""
    seat = seat or k.straw; rbox(b, x - .17 * s, x + .17 * s, y - .17 * s, y + .17 * s, z + .385 * s, z + .43 * s, seat, .008, 'u'); [b.box(x + a * .145 * s - .02, x + a * .145 * s + .02, y + c * .145 * s - .02, y + c * .145 * s + .02, z, z + .385 * s, k.old, 'tu') for a in (-1, 1) for c in (-1, 1)]; b.quad((x - .145 * s, y - .15 * s, z + .15 * s), (x + .145 * s, y - .15 * s, z + .15 * s), (x + .145 * s, y - .15 * s, z + .185 * s), (x - .145 * s, y - .15 * s, z + .185 * s), k.old); b.quad((x - .15 * s, y + .145 * s, z + .15 * s), (x - .15 * s, y - .145 * s, z + .15 * s), (x - .15 * s, y - .145 * s, z + .185 * s), (x - .15 * s, y + .145 * s, z + .185 * s), k.old)


def table(b, k, x, y, z, r=.38, cloth=None, n=3):
    """Small table with a cloth whose corners hang down, tea glasses on it."""
    rbox(b, x - r, x + r, y - r, y + r, z + .70, z + .735, k.old, .010, 'u'); [b.box(x + a * r * .80 - .024, x + a * r * .80 + .024, y + c * r * .80 - .024, y + c * r * .80 + .024, z, z + .70, k.old, 'tu') for a in (-1, 1) for c in (-1, 1)]
    if cloth:
        R = r + .012; zt = z + .742; b.face(((x - R, y - R, zt), (x + R, y - R, zt), (x + R, y + R, zt), (x - R, y + R, zt)), cloth, ((0, 0), (2 * R, 0), (2 * R, 2 * R), (0, 2 * R)))
        for (ax, ay), (ex, ey) in (((-1, -1), (1, -1)), ((-1, 1), (-1, -1)), ((1, -1), (1, 1))): A, E = np.array([x + ax * R, y + ay * R, zt]), np.array([x + ex * R, y + ey * R, zt]); o = np.array([ay == ey == -1 and 0 or (ax if ax == ex else 0), -1 if ay == ey == -1 else 0, 0]) * .012; b.face((A + o + (0, 0, -.27), (A + E) / 2 + o * 2 + (0, 0, -.15), E + o + (0, 0, -.27), E, A), cloth, ((0, -.27), (R, -.15), (2 * R, -.27), (2 * R, 0), (0, 0)))
    for i in range(n): a = 1.1 + i * 2.2; glass_tea(b, k, x + r * .55 * math.cos(a), y + r * .55 * math.sin(a), z + .742)


def tea_house():
    """Small wooden tea house; at its left a terrace on posts under a vine-grown pergola with tables. 9.4 × 5 m, 5.2 m high."""
    b = B('tea_house', 941); k = K(941, wood='#7a583c', old='#8f7152', board='#6f5038', tile='#96543c'); xb, w, D, fz, h = 3.7, 9.4, 5.0, .55, 3.25; bd = M.planks('th_wall', '#73533a', .17, 'v', .45, 81, strips=.04); gn = M.chest('th_green', '#7a5a40', .3, 82, paint='#3f6f5a', wear=.35); k.straw = P.wicker('th_straw', '#a08a58', .040); k.lamps = (1, 3, 4)
    k.white = gn; k.paint = '#3f6f5a'; hs = [win(b, k, 4.05, fz + .80, 1.15, 1.25, cols=3, rows=3, trim='wood', fr=gn), gate(b, k, 5.72, fz, 1.05, 2.05, depth=.12, leaves=1, frame='wood', m=gn), win(b, k, 7.25, fz + .80, 1.55, 1.25, cols=4, rows=3, trim='wood', fr=gn)]; b.wall(xb, w, fz, h, 0, hs, bd, .10); b.wall(xb, w, BASE, fz, 0, [], k.stone, .2); [rbox(b, x - .07, x + .07, -.055, .02, fz, h, k.wood, .010, 'btu', 'z') for x in (xb + .05, 5.42, 7.0, w - .05)]
    with side(b, D, xb): hs = [win(b, k, .75, fz + .80, 1.35, 1.25, cols=3, rows=3, trim='wood', fr=gn), win(b, k, 2.95, fz + .80, 1.35, 1.25, cols=3, rows=3, trim='wood', fr=gn)]; b.wall(0, D, fz, h, 0, hs, bd, .10); [rbox(b, x - .07, x + .07, -.055, .02, fz, h, k.wood, .010, 'btu', 'z') for x in (.05, 2.5, D - .05)]
    zr = hip(b, k, xb, w, 0, D, h, .44, k.tile, .85, seed=80); chimney(b, k, 7.4, 2.9, h + .9, zr + .6, .5); b.tube([(5.0, 2.2, h + .7), (5.0, 2.2, zr + .35)], .075, k.iron, 7); b.lathe([(.15, 0), (.02, .12)], k.iron, 7, 5.0, 2.2, zr + .40); closed(b, w, D, h, k.boards, xb)
    signboard(b, k, 4.55, 7.95, h - .60, h - .12, -.72, 'ÇAY EVİ', '#6b2d20', name='th', size=.78)
    # terrace with pergola: boards on beams and posts, behind the posts a wall of field stones holds the slope
    b.quad((0, -.60, fz), (xb, -.60, fz), (xb, D, fz), (0, D, fz), k.lying); rbox(b, -.05, xb, -.66, -.56, fz - .24, fz + .012, k.wood, .012, 'b'); rbox(b, -.05, .06, -.66, D, fz - .24, fz + .012, k.wood, .012, 'r', 'y'); [rbox(b, x - .08, x + .08, y - .08, y + .08, -2.6, fz - .24, k.wood, .012, 'tu', 'z') for x, y in ((.06, -.55), (1.9, -.55), (.06, 1.3), (.06, 3.1), (.06, D - .2))]; b.box(.40, xb, -.22, D, BASE, fz - .10, k.stone, 'brtu')
    crossed(b, k.old, (.02, D - .1), (.02, -.58), fz, .88, 4); crossed(b, k.old, (.02, -.58), (2.2, -.58), fz, .88, 2)
    zp = 2.75; [rbox(b, x - .055, x + .055, y - .055, y + .055, fz, zp, k.wood, .012, 'tu', 'z') for x, y in ((.08, -.5), (2.2, -.5), (.08, 1.6), (2.2, 1.6), (.08, D - .15))]; [rbox(b, x - .05, x + .05, -.95, D + .2, zp, zp + .12, k.wood, .010, 'b', 'y') for x in (.08, 2.2, 3.55)]; [rbox(b, -.45, xb - .03, y - .035, y + .035, zp + .12, zp + .20, k.old, .008, 'br') for y in np.linspace(-.8, D, 9)]
    bulbs(b, k, [(-.50, 4.7, zp + .06), (-.50, 1.95, zp + .06), (-.50, -1.0, zp + .06), (2.2, -1.02, zp + .06), (3.62, -1.02, zp + .06)])
    vine(b, k, (.05, 1.6, 0), zp + .22, (-.4, xb - .1, -.9, D), 5); cl = M.check('th_cl', '#a8342a', '#e2d5b8', .085); cl2 = M.check('th_cl2', '#35597a', '#ded6c4', .085, 1)
    table(b, k, .95, .55, fz, .38, cl); [stool(b, k, x, y, fz) for x, y in ((.95, -.12), (.40, .62), (1.62, .70), (1.0, 1.22))]; table(b, k, 1.25, 2.9, fz, .38, cl2); [stool(b, k, x, y, fz) for x, y in ((.60, 2.85), (1.92, 3.0), (1.2, 3.62))]; table(b, k, 2.85, .35, fz, .34, cl); [stool(b, k, x, y, fz) for x, y in ((2.25, .30), (2.9, 1.0))]
    sm = P.shine('th_samovar', '#c79a48', .16, 6., .3); b.lathe([(.12, 0), (.075, .06), (.15, .15), (.175, .30), (.14, .44), (.10, .52), (.0, .54)], sm, 10, 3.3, 1.55, fz + .74); b.lathe([(.05, 0), (.085, .06), (.05, .14), (0, .17)], k.t.can, 7, 3.3, 1.55, fz + 1.28); b.box(3.285, 3.315, 1.33, 1.42, fz + .90, fz + .93, sm); rbox(b, 2.95, 3.65, 1.15, 2.05, fz + .70, fz + .74, k.old, .01); [b.box(x - .025, x + .025, y - .025, y + .025, fz, fz + .7, k.old, 'tu') for x in (3.02, 3.58) for y in (1.22, 1.98)]; [glass_tea(b, k, 3.05, 1.24 + .12 * i, fz + .74) for i in range(2)]
    steps(b, k, 5.45, 7.0, 3, .183, .30); rbox(b, 7.3, 8.95, -.50, -.10, .42, .47, k.old, .01); [rbox(b, x, x + .08, -.46, -.14, 0, .42, k.old, .01) for x in (7.45, 8.7)]; tin_pot(b, k, 5.15, -.25, 0, 1.2, 3); tin_pot(b, k, 4.72, -.22, 0, 1.05, 4, '#ef7fa0'); tin_pot(b, k, 9.15, -.22, 0, 1.2, 7, '#e58a2c'); [tin_pot(b, k, x, -.52, fz + .86, .75, i, c) for i, (x, c) in enumerate(((.5, '#e4392b'), (1.6, '#ef7fa0')))]
    with b.at(x=xb): foot(b, k, w - xb, .5, 9410, 60, skip=((1.6, 3.5),))
    blades(b, k.t.grass, [(-.1, -.6, 0), (-.1, D, 0)], 70, .34, 5, (-.5, 0, 0)); blades(b, k.t.grass, [(0, -.66, 0), (xb, -.66, 0)], 50, .34, 6); ferns(b, k, [(-.12, .4, 0), (-.15, 2.2, 0), (-.1, 3.9, 0), (1.2, -.7, 0), (2.9, -.66, 0)], 7, .42, 6, 4); b.extras = dict(kind='house', door=6.25, floors=1, wall=w); return b


def vine(b, k, root, z, area, seed=0):
    """Vine over a pergola: a twisted stem, a loose carpet of leaves that hangs over the edges, a few bunches of dark grapes."""
    r = np.random.default_rng(seed); x0, x1, y0, y1 = area; X, Y, _ = root; b.tube([(X, Y + .08, -.1), (X - .04, Y + .11, .9), (X + .04, Y + .06, 1.8), (X, Y + .1, z)], [.050, .044, .036, .03], k.t.bark, 5); m = M.spray('kd_vine', '#2c561e', '#6b9038', .175, 3, soft=.5)
    nx, ny = max(2, round((x1 - x0) / .80)), max(2, round((y1 - y0) / .80))
    for i in range(nx):
        for j in range(ny):
            if r.random() < .12: continue
            leafy(b, m, (x0 + (x1 - x0) * (i + r.uniform(.25, .75)) / nx, y0 + (y1 - y0) * (j + r.uniform(.25, .75)) / ny, z + r.uniform(.0, .16)), (r.normal(-.14, .22), r.normal(-.14, .22), 1.), r.uniform(.48, .66), seed * 97 + i * 31 + j, 10)
    for i in range(round((y1 - y0) / .44)): y = y0 + .44 * i + r.uniform(0, .3); leafy(b, m, (x0 - r.uniform(-.04, .06), y, z - r.uniform(.02, .34)), (-1., r.normal(0, .3), .30), r.uniform(.28, .42), seed * 89 + i, 9, False, 1.3)
    for i in range(round((x1 - x0) / .44)): x = x0 + .44 * i + r.uniform(0, .3); leafy(b, m, (x, y0 - r.uniform(-.04, .06), z - r.uniform(.02, .38)), (r.normal(0, .3), -1., .30), r.uniform(.28, .42), seed * 83 + i, 9, False, 1.3)
    gp = P.plain('kd_grape', '#3a2348', .3, .6, vary=.3, scale=30.)
    for x, y in ((x0 + .10, y0 + .5), (x0 + .15, y0 + 2.2), (x0 + .7, y0 + .10), (x0 + 1.9, y0 + .12), (x0 + 2.9, y0 + .2)): b.lathe([(.0, -.34), (.045, -.24), (.062, -.12), (.0, -.03)], gp, 6, x, y, z)


# ==================================================================================================== mill
WHEEL = (-.52, 2.35, 1.35)                                                       # where the wheel of the mill turns (its centre), beside the left wall


def mill():
    """Water mill of field stones over the stream; at its left the shaft of the wheel (model mill_wheel), the race with running water and the end of the wooden flume that feeds it. 6.4 × 5.4 m, 5 m high."""
    b = B('mill', 951); st = M.rubble('ml_stone', .40, seed=9, moss=.62, tone=1.10); k = K(951, stone=st, wood='#6b4a33'); rf = M.hartama('ml_roof', '#83786a', seed=9, moss=.72); k.lamps = (1, 3); w, D, h = 6.4, 5.4, 2.85; pit = .55; hs = [win(b, k, .85, 1.25, .62, .75, rows=2, depth=.22), gate(b, k, 2.55, .17, 1.25, 1.95, depth=.24), win(b, k, 4.85, 1.25, .62, .75, rows=2, depth=.22)]; b.wall(0, w, BASE, h, 0, hs, st, .26); quoins(b, k, 0, h, h=.33, a=.5, e=.3)
    with side(b, D): hs = [(D - WHEEL[1] - .16, D - WHEEL[1] + .16, WHEEL[2] - .16, WHEEL[2] + .16), win(b, k, 4.35, 1.45, .55, .65, rows=2, depth=.22)]; b.wall(0, D, BASE, h, 0, hs, st, .26); b.face(((0, -.01, h), (D, -.01, h), (D / 2, -.01, h + D / 2 * pit)), M.planks('ml_gab', '#6b4b34', .21, 'v', .8, 91, gap=.014)); rbox(b, -.05, D + .05, -.08, .02, h - .10, h + .08, k.wood, .012, 'b'); win(b, k, D / 2 - .28, h + .40, .56, .58, y=-.10, rows=2, depth=.05); b.box(D - WHEEL[1] - .16, D - WHEEL[1] + .16, .2, .25, WHEEL[2] - .16, WHEEL[2] + .16, k.hole, 'b')
    ze, zr = saddle(b, k, 0, w, 0, D, h + .05, pit, rf, .95, .70, .55, kind='wood', seed=90, cap=k.old, amp=.05); wx, wy, wz = WHEEL; b.tube([(-1.25, wy, wz), (.3, wy, wz)], .085, k.wood, 7, True)
    rbox(b, -1.34, -1.10, wy - .22, wy + .22, -2.5, wz - .12, k.stone, .03, 'ur'); rbox(b, -1.38, -1.08, wy - .27, wy + .27, wz - .13, wz + .13, k.wood, .02)      # bearing block outside
    fz = wz + 1.66; y0, y1 = wy + .1, D + 1.4                                     # flume: comes from the hill, ends above the wheel
    for x in (wx - .30, wx + .30): rbox(b, x - .025, x + .025, y0, y1, fz, fz + .30, k.old, .006, '', 'y')
    rbox(b, wx - .33, wx + .33, y0, y1, fz - .05, fz, k.old, .006, '', 'y'); b.quad((wx - .27, y0, fz + .16), (wx + .27, y0, fz + .16), (wx + .27, y1, fz + .16), (wx - .27, y1, fz + .16), M.water('ml_water', foam=.1)); [rbox(b, x - .05, x + .05, y - .05, y + .05, -2.5, fz - .05, k.wood, .010, 'tu', 'z') for y in (3.4 + .9, D + .9) for x in (wx - .34, wx + .34)]; [rbox(b, wx - .48, wx + .48, y - .05, y + .05, fz - .16, fz - .05, k.wood, .010) for y in (3.4 + .9, D + .9)]
    wf = M.fall_('ml_fall'); P.skin(b, [[(wx - .24 + .48 * i / 4, y0 - .02 - .30 * t ** .8, fz + .15 - .46 * t - .02 * math.sin(i * 2)) for i in range(5)] for t in (1., .6, .25, 0.)], wf, two=True)
    b.quad((-1.36, -.55, .05), (0, -.55, .05), (0, D + .9, .05), (-1.36, D + .9, .05), M.race('ml_race', wx, wy)); q = np.random.default_rng(8)      # the race: running water between two rows of stones
    for i in range(9): y = -.6 + (D + 1.2) * i / 9 + q.uniform(0, .25); s = q.uniform(.26, .42); rockform(b, -1.46 - q.uniform(0, .10), y, .02, s * .8, s, s * .75, k.t.rock, 960 + i, 1, 8, .1, low=-.4)
    for x, s in ((-1.0, .30), (-.45, .36), (-.05, .28)): rockform(b, x, -.62, -.02, s, s * .8, s * .7, k.t.rock, int(x * 50) + 980, 1, 8, .1, low=-.4)
    msn = M.dressed('ml_mill', 2., 2., ('#9a958a', '#a8a295'), seed=5, moss=.15)      # old millstone leaning at the wall
    with b.at(x=5.95, y=-.30, z=.52, rx=78): P.turn(b, [(.10, -.09), (.50, -.09), (.52, -.05), (.52, .07), (.10, .09), (.10, -.09)], msn, 16)
    [sack(b, k, x, y, .0, .24, .20, .32, None, i, True, i * 50) for i, (x, y) in enumerate(((1.95, -.28), (1.50, -.32)))]; sack(b, k, 1.75, -.30, .50, .24, .19, .28, None, 6); steps(b, k, 2.35, 4.0, 1); lamp(b, k, 3.17, -.46, h - .14, .06); sepet(b, k, 4.35, -.38, 0, .9); chimney(b, k, 4.8, 3.3, h + .7, zr + .45, .5)
    foot(b, k, w, .4, 9510, 70, skip=((2.2, 4.2),)); ferns(b, k, [(-1.55, .5, .1), (-1.5, 1.9, .1), (-1.55, 3.6, .1), (-.12, .25, .25), (-.12, 4.7, .1)], 95, .50, 6, 4)
    for i, (y, z, r_) in enumerate(((1.0, .5, .30), (3.3, .7, .34), (3.7, 1.6, .26), (4.4, .45, .30), (.55, .4, .24))): leafy(b, k.t.spray, (-.03, y, z), (-1., 0., .25), r_, 77 + i, 8, False, 1.4)
    b.extras = dict(kind='house', door=3.2, floors=1, wall=w, wheel=[round(v, 3) for v in WHEEL], radius=1.6, axis='x'); return b


def mill_wheel():
    """Wooden water wheel, 3.2 m across, 0.6 m wide; the centre is the origin, it turns about the x axis (which points along the trail)."""
    b = B('mill_wheel', 952); k = K(951, wood='#7a5c42', old='#8a6f54'); wd = M.chest('mw_wood', '#82664b', .62, 5, run=.8, moss=.42); R0, R1, W = 1.18, 1.52, .27; n = 24; ang = np.arange(n) * TAU / n; pt = lambda r, a, x: (x, r * math.cos(a), r * math.sin(a))
    for s in (-1, 1):
        for i in range(n):                                                       # rims: planks along the circle
            a, c = ang[i], ang[i] + TAU / n; x0, x1 = s * W - .028, s * W + .028; o = i * 3.1
            for x in (x0, x1): q = [pt(R0, a, x), pt(R1, a, x), pt(R1, c, x), pt(R0, c, x)]; uv = [(o, 0), (o, .34), (o + .38, .34), (o + .38, 0)]; b.face(q[::-1] if x == x0 else q, wd, uv[::-1] if x == x0 else uv, (i % 6) * .17)
            b.quad(pt(R1, a, x0), pt(R1, a, x1), pt(R1, c, x1), pt(R1, c, x0), wd); b.quad(pt(R0, a, x1), pt(R0, a, x0), pt(R0, c, x0), pt(R0, c, x1), wd)
    for i in range(n):                                                            # buckets
        a = ang[i]; p, q = np.array(pt(R0 + .01, a, 0.)), np.array(pt(R1 + .06, a + .16, 0.)); d = q - p; t = np.cross(d, (1., 0, 0)); t = t / np.linalg.norm(t) * .016; A = [np.array([-W, 0, 0]), np.array([W, 0, 0])]; b.quad(p + A[1] + t, p + A[0] + t, q + A[0] + t, q + A[1] + t, wd); b.quad(p + A[0] - t, p + A[1] - t, q + A[1] - t, q + A[0] - t, wd); b.quad(q + A[0] - t, q + A[1] - t, q + A[1] + t, q + A[0] + t, wd)
    for s in (-1, 1):
        for a in np.arange(4) * TAU / 8: beam(b, pt(-R0 - .06, a, s * (W - .05)), pt(R0 + .06, a, s * (W - .05)), .075, .11, k.wood, up=(1, 0, 0))
    b.tube([(-W - .22, 0, 0), (W + .22, 0, 0)], .15, k.wood, 10, True); [b.tube([(x - .03, 0, 0), (x + .03, 0, 0)], .165, k.iron, 10, True) for x in (-W - .12, W + .12)]; b.extras = dict(kind='prop', axis='x', radius=1.6); return b


def mill_channel():
    """Wooden water channel on posts, 6 m along x, water level at z = 2.95; pieces can be joined."""
    b = B('mill_channel', 953); k = K(951, wood='#6b4a33', old='#7c6047'); L = 6.0; z = 2.78; wd = M.chest('mc_wood', '#6a4e37', .6, 6, run=.8, moss=.45); x0, x1 = -L / 2, L / 2
    for i in range(2):
        a, e = x0 + i * L / 2, x0 + (i + 1) * L / 2
        for y in (-.30, .30): rbox(b, a, e, y - .025, y + .025, z, z + .34, wd, .006)
        rbox(b, a, e, -.33, .33, z - .05, z, wd, .006)
    for x in (x0 + .05, -1.5, 0, 1.5, x1 - .05): rbox(b, x - .035, x + .035, -.42, .42, z + .34, z + .39, wd, .006, '', 'y'); [rbox(b, x - .035, x + .035, s * .36 - .03, s * .36 + .03, z - .12, z + .34, wd, .006, '', 'z') for s in (-1, 1)]
    b.quad((x0, -.275, z + .17), (x1, -.275, z + .17), (x1, .275, z + .17), (x0, .275, z + .17), M.water('mc_water', foam=.12)); r = np.random.default_rng(3)
    for x in (-2.2, 2.2): [beam(b, (x, s * .62, -1.5), (x, s * .30, z - .12), .11, .11, k.wood) for s in (-1, 1)]; rbox(b, x - .06, x + .06, -.52, .52, z - .17, z - .05, k.wood, .010, '', 'y'); beam(b, (x + .07, -.52, .7), (x + .07, .38, 2.1), .04, .10, k.old); beam(b, (x - .07, .52, .7), (x - .07, -.38, 2.1), .04, .10, k.old); [rockform(b, x + s * .1, s * .55, .02, .22, .2, .16, k.t.rock, int(x * 3) + 70 + s, 1, 9, .1, low=-.3) for s in (-1, 1)]
    for a, e in ((-2.2, -.6), (2.2, .6)): beam(b, (a, 0, 1.55), (e, 0, z - .1), .08, .09, k.wood)
    dr = M.fall_('ml_fall'); [b.tube([(x, -.34, z - .02), (x + .01, -.35, z - .5 * l), (x, -.34, z - l)], [.007, .005, .002], dr, 4) for x, l in ((-1.1, .8), (.4, 1.3), (1.9, .6))]
    ferns(b, k, [(-2.3, -.8, 0), (2.4, -.75, 0), (-2.0, .8, 0)], 5, .42); blades(b, k.t.grass, [(-2.6, -.6, 0), (-1.8, -.6, 0)], 24, .3, 5); blades(b, k.t.grass, [(1.8, -.6, 0), (2.6, -.6, 0)], 24, .3, 6); b.extras = dict(kind='prop', water=round(z + .17, 3), span=6.0); return b


def _house(d):
    """Room in the picture: left end wall and front first, then the roof; little for undersides of eaves, for what looks away and for the foot in the ground."""
    c = d.V[d.tri].mean(1); n = d.fn; w = np.ones(len(n)); pa = np.bincount(d.poly, d.area)[d.poly]; w = np.where(n[:, 2] < -.5, .60, w); w = np.where((n[:, 2] > .3) & (pa > .3), .88, w); w = np.where(n[:, 0] < -.8, np.where(pa > .8, 1.62, 1.05), w); w = np.where(n[:, 0] > .5, .45, w); w = np.where(n[:, 1] > .5, .55, w); return np.where((c[:, 2] < 1.2) & (np.abs(n[:, 2]) < .5), w * .94, w)


PROPS = {f.__name__: f for f in (konak_a, konak_b, konak_c, konak_d, hut_yayla_a, hut_yayla_b, serender, tea_station, tea_house, mill, mill_wheel, mill_channel)}
WEIGHT = {n: _house for n in PROPS if n not in ('serender', 'mill_wheel', 'mill_channel')}
LOW = {}
VIEWS = {}
