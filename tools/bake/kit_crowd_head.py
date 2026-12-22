"""Spectators, part 3: heads. Faces, hair and hats as distance fields in head space (X forward, Y to the left ear, Z up, origin at the base of the skull,
metres for a 1.80 m person) and their colours as functions of the same coordinates."""
import math
from dataclasses import dataclass
import numpy as np
from kit_crowd_body import F32, Sweep, V, box, bump, capsule, ellipsoid, nrm, plane, rot_axis, smax, smin, sphere, step
from noise import cells, fbm
from look import lin


@dataclass
class Face:
    skin: str = '#c99a78'
    hair: str = '#2a1c14'
    style: str = 'short'                                                       # short, side, long, pony, bob, curly, bald, bun, none
    hat: str = ''                                                              # beanie, flatcap, cap, scarf
    hatc: tuple = ('#7d2f2a', '#e8dcc4')
    woman: float = 0.0
    age: float = 0.2                                                           # 0 = 20 years … 1 = 75
    nose: float = 1.0
    jaw: float = 1.0
    full: float = 0.0                                                          # fuller cheeks
    smile: float = 0.8
    open: float = 0.0                                                          # 0 closed … 1 shouting
    beard: float = 0.0                                                         # 0 shaved, .4 stubble, 1 full
    moust: float = 0.0
    glasses: str = ''
    brow: float = 1.0
    seed: int = 1
    size: float = 1.03


SI = lambda y: np.where(y < 0, -1, 1).astype(F32)


class Head:
    def __init__(h, fc): h.f = fc; h.w = .0265 + .004 * fc.smile; h.gap = .024 * fc.open; h.drop = .55 * h.gap; h.zm = .0475

    def fold(h, P): P = np.array(P, F32); P[:, 1] = np.abs(P[:, 1]); return P
    def skull(h, P):
        P = h.fold(P); f = h.f; d = ellipsoid(P, (.004, 0, .148), (.099, .077 - .003 * f.woman, .089)); return smin(d, ellipsoid(P, (.038, 0, .138), (.062, .065, .072)), .03)

    def lip_z(h, y): return h.zm + (.0075 * h.f.smile + .001) * np.clip(np.abs(y) / h.w, 0, 1.25) ** 2 - .002 * h.f.smile

    def face(h, P):
        """Head without hair."""
        f = h.f; w, a = f.woman, f.age; P = h.fold(P); y = P[:, 1]; low = np.array(P); low[:, 2] += h.drop * step(.060, .030, P[:, 2]); jw = (1 - .10 * w) * f.jaw; L = low                                  # low: the jaw drops when the mouth opens
        d = h.skull(P); d = smin(d, ellipsoid(L, (.040, 0, .077), (.057, .0605 - .002 * w + .003 * f.full, .078)), .035); d = smin(d, ellipsoid(L, (.050, .034, .052), (.032, .024 + .003 * f.full, .030)), .02); d = smin(d, capsule(L, (.006, .0455 * jw, .064), (.074, .021 * jw, .017), .0150 + .003 * f.full, .0155), .032); d = smin(d, ellipsoid(L, (.0835, 0, .0185), (.0165, .0195 * jw, .0145 - .001 * w)), .018)
        d = smin(d, ellipsoid(P, (.060, .043, .091), (.030, .0225, .0215)), .022); d = smin(d, sphere(P, (.0765 + .002 * f.smile, .034 + .002 * f.smile, .069 + .006 * f.smile), .0135 + .0035 * f.smile + .003 * f.full), .017)
        d = smin(d, capsule(P, (.0925 - .002 * w, .013, .1385), (.071, .050, .1405), .0105 - .002 * w, .009), .018); d = smax(d, -ellipsoid(P, (.1035, .0325, .1205), (.0165, .0235, .0125)), .015)
        n = f.nose; d = smin(d, capsule(P, (.0925, 0, .1335), (.1120 + .004 * (n - 1), 0, .0950), .0068, .0088 * n), .013); d = smin(d, sphere(P, (.1138 + .006 * (n - 1), 0, .0900 - .003 * a), .0103 * n - .0010 * w), .008); d = smin(d, sphere(P, (.1025, .0118 * n, .0855), .0072 * n), .006)
        d = smin(d, ellipsoid(L, (.0755, 0, .0545), (.0240, .032, .025)), .016)
        zl = h.lip_z(y).astype(F32); xl = .0988 - 11.5 * np.minimum(y, h.w * 1.15) ** 2; th = np.clip(1 - (y / (h.w * 1.02)) ** 2, 0, 1) ** .5; g = h.gap * th; q = np.stack([P[:, 0] - xl, P[:, 2] - zl], 1)
        up = np.hypot(q[:, 0] + .001, q[:, 1] - .0042 * th) - (.0018 + (.0024 + .0014 * w) * th); lo = np.hypot(q[:, 0] + .002, q[:, 1] + g + .0052 * th) - (.0020 + (.0030 + .0018 * w) * th); k = y < h.w * 1.12; d = np.where(k, smin(d, np.where(k, np.minimum(up, lo), 1), .0045), d); line = np.hypot(q[:, 0] - .004, q[:, 1] * 1.0) - .0030 if h.gap < .003 else None
        if line is not None: d = np.where(k, smax(d, -line, .003), d)
        else: d = np.where(k, smax(d, -np.maximum(np.abs(q[:, 1] + g / 2) - g / 2 + .0004, np.abs(q[:, 0] - .002) - .010), .002), d)
        fo = np.stack([np.interp(P[:, 2], [.045, .062, .082], [.0385, .0325, .0195])], 1)[:, 0]; d = d + (.0018 * f.smile + .0016 * a) * bump(y, fo, .0035) * step(.038, .050, P[:, 2]) * step(.090, .078, P[:, 2]) * step(.05, .07, P[:, 0])
        e = (.0660, .0325, .1205); r = np.sqrt((P[:, 0] - e[0]) ** 2 + (y - e[1]) ** 2 + (P[:, 2] - e[2]) ** 2); ap = h.almond(P); lid = smax(r - .0296, np.hypot(y - .0325, (P[:, 2] - .1205) * 1.25) - .0195, .006); d = smin(d, lid, .0040); d = np.where((ap < 0) & (P[:, 0] > e[0] + .012), r - .0281, d); d = h._moust(P, d)
        c, s = math.cos(.30), math.sin(.30); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[math.cos(-.2), 0, math.sin(-.2)], [0, 1, 0], [-math.sin(-.2), 0, math.cos(-.2)]]); big = 1 + .10 * a; ear = ellipsoid(P, (-.006, .0785, .1040), (.0175 * big, .0066, .0268 * big), R); ear = smax(ear, -ellipsoid(P, (.000, .0870, .1060), (.0090, .0068, .0160), R), .005); return smin(d, ear, .007)

    def _mo(h, P):
        P = h.fold(P); c, s = math.cos(.42), math.sin(.42); R = np.array([[1, 0, 0], [0, c, s], [0, -s, c]]).T; return ellipsoid(P, (.0980, .0135, .0648), (.0085, .0180, .0062), R)
    def _moust(h, P, d): return smin(d, h._mo(P), .003) if h.f.moust else d

    def almond(h, P):
        """Opening of the lids seen from the front: negative inside."""
        y, z = np.abs(P[:, 1]) - .0325, P[:, 2] - .1205 - .07 * (np.abs(P[:, 1]) - .0325); w = .0158; t = np.clip(1 - (y / w) ** 2, 0, 1); f = h.f; up, lo = (.0076 + .0010 * f.woman - .0014 * f.age - .0008 * f.smile) * t ** .7, (.0058 - .0022 * f.smile) * t ** .8; return np.where(np.abs(y) < w, np.where(z > 0, z - up, -z - lo) * .9, np.hypot(np.abs(y) - w, z)).astype(F32)

    # ---- hair and hats
    LINES = {'short': [(0, .186), (28, .190), (48, .180), (62, .150), (72, .100), (84, .098), (92, .128), (112, .120), (128, .060), (180, .030)], 'side': [(0, .184), (25, .189), (48, .176), (62, .150), (72, .105), (84, .102), (92, .128), (112, .118), (128, .058), (180, .030)],
             'long': [(0, .188), (30, .184), (55, .160), (72, .120), (85, .060), (100, .020), (180, .00)], 'bald': [(0, .40), (62, .40), (74, .150), (84, .102), (92, .128), (112, .120), (128, .060), (180, .034)]}

    def region(h, P, line): az = np.degrees(np.arctan2(np.abs(P[:, 1]), P[:, 0] - .012)); L = np.array(h.LINES[line], float); return P[:, 2] - np.interp(az, L[:, 0], L[:, 1]) + (.18 * step(140, 180, az) * np.maximum(0, P[:, 2] - .19) if line == 'bald' else 0)

    def strands(h, P, n=26, flow='down'):
        """Relief of combed hair, −1 … 1."""
        a = np.arctan2(P[:, 1], P[:, 0] - .01); b = np.arctan2(P[:, 1], P[:, 2] - .10); u = b if flow == 'back' else a; v = P[:, 0] if flow == 'back' else P[:, 2]; q = np.stack([np.cos(u) * n / 6.3, np.sin(u) * n / 6.3, v * 9], 1).astype(F32); return (fbm(q, 1.0, 2, .5, h.f.seed) - .5) * 2.6 + .5 * (fbm(q * np.array([3, 3, 1], F32), 1.0, 2, .5, h.f.seed + 3) - .5)

    def hair(h, P):
        f = h.f; st = f.style
        if st in ('none', ''): return None
        line = {'short': 'short', 'side': 'side', 'curly': 'short', 'bald': 'bald'}.get(st, 'long'); r = h.region(P, line); sk = h.skull(P); z = P[:, 2]; hat = bool(f.hat); flow = 'down' if st in ('long', 'bob', 'curly') or hat else 'back'; g = h.strands(P, 26, flow); edge = step(-.004, .055 if f.woman > .5 else .034, r)
        if st in ('short', 'side'): t = (.007 + .013 * step(.13, .22, z) + .006 * step(.02, .09, P[:, 0]) * step(.19, .22, z) + (.006 * step(-.05, .05, P[:, 1]) * step(.17, .21, z) if st == 'side' else 0)) * (.45 if hat else 1) + .0035 * g
        elif st == 'bald': t = .0055 + .002 * g
        elif st == 'curly': f1, _, r_, _ = cells(np.asarray(P / np.array([1, 1, 1.1], F32), F32), .020, .8, f.seed); t = (.030 + .012 * step(.10, .20, z)) * (.5 if hat else 1) + .010 * (1 - np.clip(f1 / .013, 0, 1.3)); edge = step(-.006, .014, r)
        else: t = .012 + .008 * step(.14, .23, z) + .0038 * g; t = t - .006 * bump(P[:, 1], .012, .005) * step(.17, .20, z) * step(-.07, .0, P[:, 0])                        # parting
        d = sk - (t * edge - .006 * (1 - edge) - .035 * step(-.004, -.045, r))
        if st in ('long', 'bob'):
            zl = -.130 if st == 'long' else -.012; body = ellipsoid(P, (-.018, 0, .075), (.092, .094, .115)); s = Sweep([(-.010, 0, .13), (-.022, 0, .06), (-.034, 0, -.02), (-.046, 0, -.10), (-.052, 0, -.17)], V(1, 0, 0), [(.060, .092, .090, .090, 2.2), (.060, .088, .094, .094, 2.3), (.050, .074, .096, .096, 2.3), (.036, .058, .098, .098, 2.2), (.026, .040, .080, .080, 2.0)] if st == 'long' else [(.060, .092, .090, .090, 2.2), (.064, .088, .097, .097, 2.3), (.066, .080, .098, .098, 2.3), (.04, .05, .06, .06, 2.0), (.03, .03, .03, .03, 2.0)], 30)
            c = smin(body, s(P), .03) - .005 * g; c = smax(c, zl + .018 * (fbm(np.stack([np.arctan2(P[:, 1], P[:, 0]) * 3, P[:, 2] * 0, P[:, 2] * 0], 1).astype(F32), 1., 2, .5, f.seed + 9) - .5) * 2 - z, .012); c = smax(c, P[:, 0] - (.026 + .10 * np.maximum(0, z - .10) - .10 * np.maximum(0, .06 - z)), .012); c = smax(c, -(h.face(P) - .001), .003) if st == 'bob' else c; d = smin(d, c, .010)
            if st == 'long' or f.hat == '':                                                                                     # locks that frame the face
                Q = h.fold(P); e_ = -.135 if st == 'long' else .0; lk = Sweep([(.062, .016, .222), (.078, .050, .190), (.063, .074, .130), (.040, .084, .060), (.036, .080, -.02 if st == 'long' else .03), (.050, .070, e_)], V(1, .6, 0), [(.010, .012, .020, .020, 2), (.011, .014, .022, .022, 2), (.012, .016, .021, .021, 2), (.013, .018, .021, .021, 2), (.013, .018, .022, .022, 2), (.006, .008, .010, .010, 2)], 30); d = smin(d, lk(Q) - .0030 * np.sin(Q[:, 1] * 330 + Q[:, 0] * 260 + 20 * Q[:, 2]), .008)
        if st in ('pony', 'bun'):
            k = ellipsoid(P, (-.100, 0, .165), (.024, .024, .024)) if st == 'pony' else ellipsoid(P, (-.108, 0, .150), (.036, .042, .038)) - .004 * g; d = smin(d, k, .012)
            if st == 'pony': T = Sweep([(-.108, 0, .170), (-.135, .002, .140), (-.142, .006, .070), (-.134, .010, -.010), (-.126, .010, -.090)], V(-1, 0, 0), [(.014, .014, .014, .014, 2), (.024, .022, .026, .026, 2), (.026, .022, .030, .030, 2), (.020, .018, .024, .024, 2), (.004, .004, .005, .005, 2)], 30); d = smin(d, T(P) - .003 * np.sin(P[:, 1] * 420 + P[:, 2] * 40), .008)
        if hat: d = np.maximum(d, z - (.175 if f.hat != 'scarf' else -1) - .1 * np.minimum(P[:, 0], 0))
        return d

    def hatf(h, P):
        f = h.f; z = P[:, 2]; az = np.arctan2(P[:, 1], P[:, 0]); sk = h.skull(P)
        if f.hat == 'beanie':
            low = .152 - .30 * np.minimum(.03, .05 - P[:, 0]).clip(-1, 0) * 0 - .40 * (.10 - P[:, 0]) * .75; band = step(.056, .050, z - low); up = step(.17, .24, z); d = sk - .0145 - .016 * up - .0065 * band - .0014 * np.sign(np.cos(az * 34)) * np.abs(np.cos(az * 34)) ** .5; d = smax(d, low - z, .006); p = f1 = None
            q = P - np.array([-.012, 0, .272], F32); f1, *_ = cells(np.asarray(P, F32), .011, .8, 4); return np.minimum(d, np.sqrt((q * q).sum(1)) - .026 - .005 * (1 - np.clip(f1 / .007, 0, 1)))
        if f.hat == 'flatcap':
            R = rot_axis(V(0, 1, 0), math.radians(13)); d = ellipsoid(P, (.010, 0, .196), (.122, .097, .046), R); d = smin(d, sk - .012, .02); d = smax(d, plane(P, (.0, 0, .158), (.10, 0, -1)), .008); fold = .0022 * np.sin(az * 8) * step(.05, .10, np.hypot(P[:, 0], P[:, 1])) * step(.21, .235, z); R2 = rot_axis(V(0, 1, 0), math.radians(24)); b = ellipsoid(P, (.108, 0, .1690), (.052, .072, .0085), R2); return smin(d + fold, b, .008)
        if f.hat == 'cap':
            low = .163 + .06 * np.minimum(P[:, 0], .05); d = smax(sk - .0125 - .008 * step(.19, .23, z), low - z, .004); d = d + .0010 * bump(np.abs(np.sin(az * 3)), 0, .06); R2 = rot_axis(V(0, 1, 0), math.radians(12)); q = (P - np.array([.118, 0, .168], F32)) @ R2.astype(F32); c = ellipsoid(P, (.116, 0, .1680), (.074, .070, .0090), R2); return smin(d, smax(c, .066 - P[:, 0], .003), .004)
        if f.hat == 'scarf':
            fc = smin(smin(sk, ellipsoid(P, (.006, 0, .112), (.092, .087, .118)), .02), capsule(P, (.05, 0, .03), (.07, 0, .015), .036, .026), .03); neck = Sweep([(.018, 0, .06), (.012, 0, .00), (.000, 0, -.055), (-.012, 0, -.105), (-.030, 0, -.150)], V(1, 0, 0), [(.066, .078, .070, .070, 2.1), (.070, .082, .074, .074, 2.1), (.090, .100, .108, .108, 2.2), (.110, .120, .150, .150, 2.2), (.100, .128, .165, .165, 2.0)], 30)(P)
            y_ = np.abs(P[:, 1]); rip = np.sin(az * 9 + 1.4 * np.sin(z * 24 + 1)) * .0045 * step(.03, -.08, z) + (fbm(np.asarray(P, F32), 22, 2, .5, 7) - .5) * .008; d = smin(fc - .0085 - .004 * step(.17, .23, z), neck, .030) + rip + .0020 * np.sin(np.arctan2(z - .02, y_ + .02) * 16) * step(.12, .02, z); oy, oz = P[:, 1] / .0665, (z - .096) / .0850; o = (np.abs(oy) ** 2.3 + np.abs(oz) ** 2.3) ** (1 / 2.3) * .07 - .07; open_ = np.maximum(o, .020 - P[:, 0]); d = smax(d, -open_, .007); d = smax(d, (-.112 - .06 * step(.02, -.10, P[:, 0]) + .10 * np.abs(P[:, 1])) - z, .006); kn = ellipsoid(P, (.088, .004, -.018), (.017, .021, .015)); t1 = Sweep([(.092, .006, -.020), (.108, .018, -.055), (.112, .024, -.105)], V(1, 0, 0), [(.010, .010, .012, .012, 2), (.008, .008, .020, .020, 2), (.004, .004, .026, .026, 2)], 16); t2 = Sweep([(.092, .000, -.020), (.106, -.016, -.050), (.110, -.024, -.088)], V(1, 0, 0), [(.010, .010, .012, .012, 2), (.008, .008, .018, .018, 2), (.004, .004, .024, .024, 2)], 16); return np.minimum(d, smin(kn, np.minimum(t1(P), t2(P)), .006))
        return None

    # ---- colours (linear)
    def skin_colour(h, P, N=None):
        """Colour, relief and roughness of the bare head at points in head space."""
        f = h.f; P = np.asarray(P, F32); y, z, x = np.abs(P[:, 1]), P[:, 2], P[:, 0]; c0 = lin(f.skin); n1 = fbm(P, 60, 3, .6, f.seed); c = c0 * (.90 + .20 * n1)[:, None]; red = np.array((1.10, .80, .76), F32); front = step(.02, .06, x); L = lambda a, b, t: a + (b - a) * np.clip(t, 0, 1)[:, None]
        blush = (.55 + .25 * f.woman) * np.exp(-((y - .043) / .020) ** 2 - ((z - .082) / .018) ** 2) * front + .5 * np.exp(-(y / .016) ** 2 - ((z - .088) / .014) ** 2) * step(.09, .11, x) + .45 * step(.074, .082, y) * step(.055, .07, z) * step(.14, .13, z) + .2 * np.exp(-((z - .02) / .012) ** 2 - (y / .02) ** 2) * front; c = L(c, c * red, blush)
        sock = np.exp(-((y - .0325) / .019) ** 2 - ((z - .119) / .011) ** 2) * front; c = c * (1 - (.20 + .12 * f.woman) * sock)[:, None]                                # a little shade round the eyes
        if f.age > .3: w = (np.sin((z - .150 + 1.2 * y * y) * 700) > .55) * step(.155, .162, z) * step(.187, .178, z) * step(.055, .04, y); w = np.maximum(w, (np.abs((z - .1195) - (y - .0515) * np.where(z > .1195, .55, -.55)) < .0010) * step(.0505, .054, y) * step(.066, .062, y)); c = c * (1 - .30 * (f.age - .3) * w * front)[:, None]
        hair = lin(f.hair); st = fbm(np.stack([P[:, 0] * 40, P[:, 1] * 260, P[:, 2] * 60], 1).astype(F32), 1.0, 2, .5, 3)
        if f.beard > 0:
            top_ = np.interp(y, [0, .020, .036, .052, .066, .080], [.034, .034, .050, .066, .094, .125]) + .010 * (st - .5) + .006 * (n1 - .5); b = step(-.007, .011, top_ - z) * step(-.075, -.02, z) * step(-.028, .0, x + (z < .02) * .02); b = np.maximum(b * (1 - np.exp(-(y / .013) ** 2 - ((z - .034) / .003) ** 2) * .3), .9 * step(.034, .020, y) * step(.050, .058, z + .25 * y) * step(.078, .068, z + .30 * y + .006 * st) * front); k = b * (np.clip(f.beard, 0, 1) * (.55 + .45 * st * 1.4) if f.beard < .7 else (.80 + .2 * st)); c = L(c, hair * (.75 + .6 * st)[:, None], k)
        zl = h.lip_z(P[:, 1]); th = np.clip(1 - (y / (h.w * 1.04)) ** 2, 0, 1) ** .5; g = h.gap * th; u = z - zl; lipc = L(c0[None] * np.array((.92, .60, .56)), np.array([lin('#a8433f')]), np.full(1, .05 + .50 * f.woman)); on = front * step(h.w * 1.05, h.w * .98, y); lip = on * step(.0092 * th + .0016, .0072 * th + .0006, u) * step(-g - .0118 * th - .0016, -g - .0096 * th - .0006, u); c = L(c, lipc * (.9 + .2 * n1)[:, None], lip * .85)
        inside = on * (u < .0006) * (u > -g - .0006) * (g > .001) if h.gap > .003 else on * (np.abs(u) < .0011); c = np.where((inside > 0)[:, None], np.array([lin('#3a1311')]), c)
        if h.gap > .003: teeth = (inside > 0) & (u > -np.minimum(g * .62, .0085)) & (y < h.w * .86); c = np.where(teeth[:, None], np.array([lin('#fbf4e8')]) * (1 - .35 * (y / h.w) ** 2)[:, None], c)
        c = np.where(((np.abs(y - .0068 * f.nose) < .0034) & (np.abs(z - .0815) < .0020) & (x > .094))[:, None], c * .35, c)
        ya = (y - .013) / .041; zb = .1462 + .0065 * np.sin(np.clip(ya, 0, 1) ** .8 * 2.5) - .003 * np.clip(ya, 0, 1.2) + .002 * f.open; tb = (.0044 - .0014 * f.woman) * f.brow * np.interp(ya, [-.05, .1, .6, 1.0, 1.1], [.3, 1, .9, .35, 0]); b = step(tb + .0008, tb - .0010, np.abs(z - zb)) * (ya > -.08) * (ya < 1.1) * front; c = L(c, L(hair, hair * .7, st), b * .92)
        if f.moust: c = L(c, hair * (.75 + .6 * st)[:, None], step(.0022, .0004, h._mo(P)))
        ap = h.almond(P); ey = front > .5; e = (ap < 0) & ey; iy, iz = np.abs(P[:, 1]) - .0322, z - .1216; ri = np.hypot(iy, iz); ec = np.where((ri < .0070)[:, None], np.array([lin('#2f1c10')]), np.array([lin('#f1ebe2')]) * (1 - .3 * step(.004, .0, -ap))[:, None]); ec = np.where((ri < .0032)[:, None], np.array([lin('#070505')]), ec); ec = np.where((np.hypot(iy - .0022 * SI(P[:, 1]), iz - .0030) < .0019)[:, None], np.array([lin('#ffffff')]), ec); c = np.where(e[:, None], ec, c)
        lash = ey * step(.0034, .0020, ap) * (ap >= -.0004) * np.where(z > .1200, 1.0, .35 + .1 * f.woman) * (y > .015); c = L(c, np.array([lin('#160d0a')]), lash * (.80 + .15 * f.woman)); c = L(c, c * .72, ey * bump(ap, .0052, .0010) * (z > .1215) * .8)
        rough = np.where(e, .15, np.where(lip > .5, .45, .55)).astype(F32)
        if f.glasses:
            gy, gz = y - .0335, z - .1185; r = (np.abs(gy / .0235) ** 2.6 + np.abs(gz / .0185) ** 2.6) ** (1 / 2.6); ring = (np.abs(r - 1) < .085) & (x > .055); br = (y < .0115) & (np.abs(z - .1235) < .0015) & (x > .08); arm = (np.abs(z - .1235 - .06 * (.07 - x)) < .0018) & (x < .075) & (x > -.005) & (y > .052); c = np.where((ring | br | arm)[:, None], np.array([lin(f.glasses)]), c)
        return np.clip(c, .003, .9), n1 * .0006, rough, -1.0 * (inside > 0 if h.gap > .003 else 0 * z)      # −1: a mouth is not allowed to turn black

    def hair_colour(h, P):
        f = h.f; c0 = lin(f.hair); flow = 'down' if f.style in ('long', 'bob', 'curly') else 'back'; g = h.strands(np.asarray(P, F32), 44, flow); n = fbm(np.asarray(P, F32), 26, 2, .5, f.seed + 5); c = c0 * (1 + .55 * np.clip(g, -1, 1) * .8 + .5 * (n - .5))[:, None] + .010 * np.clip(g, 0, 1)[:, None]
        if f.style == 'pony': q = np.hypot(P[:, 0] + .112, P[:, 2] - .172); c = np.where((np.abs(P[:, 0] + .113) < .006)[:, None] & (q < .03)[:, None], lin('#b23a48'), c)
        return np.clip(c, .003, .85), g * .0012, np.full(len(P), .5, F32)

    def hat_colour(h, P):
        f = h.f; a, b = lin(f.hatc[0]), lin(f.hatc[1]); P = np.asarray(P, F32); z = P[:, 2]; az = np.arctan2(P[:, 1], P[:, 0]); n = fbm(P, 40, 3, .6, 2)
        if f.hat == 'beanie': low = .152 - .30 * (.10 - P[:, 0]); s = step(.056, .050, z - low); c = np.where((((z - low) % .036 < .018) & (s < .5) & (z > .20) & (z < .236))[:, None], b, a); c = np.where((z > .254)[:, None], b, c) * (.85 + .3 * n)[:, None]; rel = np.cos(az * 34) * .0012
        elif f.hat == 'flatcap': u, v = P[:, 1], P[:, 0]; k = ((np.sin(u * 420) * np.sin(v * 420) > 0) * .22 + (np.sin(u * 105) > .93) * .30 + (np.sin(v * 105) > .93) * .30); c = (a + (b - a) * np.clip(k, 0, 1)[:, None]) * (.8 + .4 * n)[:, None]; rel = n * .001
        elif f.hat == 'cap': c = np.where((P[:, 0] > .072)[:, None] & (z < .20)[:, None], b, a) * (.9 + .2 * n)[:, None]; rel = n * .0004
        else:
            u = np.stack([az * .075, z, 0 * z], 1).astype(F32); f1, _, r, _ = cells(u, .044, .75, 11); f2, _, r2, _ = cells(u + .011, .025, .8, 12); c = np.tile(a, (len(P), 1)) * (.9 + .2 * n)[:, None]; pal = np.array([lin(q) for q in (f.hatc[1], *f.hatc[2:])]); c = np.where((f1 < .0135)[:, None], pal[(r * len(pal) * .999).astype(int)], c); c = np.where((f1 < .0052)[:, None], lin('#e7c14c'), c); c = np.where(((f2 < .0052) & (f1 > .017))[:, None], lin('#5d8a55'), c); rel = n * .0008
        return np.clip(c, .003, .85), rel, np.full(len(P), .85, F32)
