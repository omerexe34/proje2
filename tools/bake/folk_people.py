"""Folk, part 2: Dayı, Teyze and the slipper. Bodies, cut and falling clothes, hands and faces come from the makers of the spectators (kit_crowd_*.py); new are bone
weights for every part, stronger faces, knitwear, slippers and the things they hold. Everybody is invented."""
import math
import numpy as np
from scipy.spatial import cKDTree
import kit_crowd_body as K
import kit_crowd_cloth as C
import kit_crowd_wear as W
import kit_crowd_cast as CA
from kit_crowd_body import BONES, F32, Build, Sweep, V, box, bump, capsule, ellipsoid, ev, hand_solid, mesh, nrm, plane, rot_axis, smax, smin, sphere, step, vnormals
from kit_crowd_bake import Part
from kit_crowd_head import Face, Head
from kit_crowd_people import Person
from folk_kit import Rig, near_w
from rider_a_skin import arm_w, leg_w, spine_w
from noise import cells, fbm
from look import lin

AR = lambda P: np.asarray(P, F32)
def mixc(a, b, t): return a + (np.asarray(b, F32) - a) * np.clip(t, 0, 1).astype(F32)[:, None]


# ---------------------------------------------------------------------------------------------------- heads
def lively(h, P, c, ro, em, iris='#6b4426', k=1.2, age=1.0):
    """Warm eyes: an iris as large as the wider opening asks for, a shaded white, laughter lines at the corners; the mouth inside is red, not black."""
    P = AR(P); x, y, z = P[:, 0], np.abs(P[:, 1]), P[:, 2]; side = np.where(P[:, 1] < 0, -1, 1).astype(F32); front = x > .04; ap = h.almond(P); e = (ap < 0) & front; iy, iz = y - .0318, z - .1210; r = np.hypot(iy, iz) / k; w = np.tile(lin('#ece3d8'), (len(P), 1)) * (1 - .38 * step(.0045, .0, -ap) - .22 * step(.1225, .1300, z))[:, None]
    ic = lin(iris) * (.75 + .9 * np.clip(-iz / .008, -.4, 1) + .35 * np.cos(np.arctan2(iz, iy) * 11) * step(.0035, .006, r))[:, None]; ec = np.where((r < .0080)[:, None], ic, w); ec = np.where(((r > .0070) & (r < .0082))[:, None], lin(iris) * .25, ec); ec = np.where((r < .0036)[:, None], lin('#070505'), ec); ec = np.where((np.hypot(iy - .0030 * side, iz - .0036) < .0024 * k ** .5)[:, None], lin('#ffffff'), ec); c = np.where(e[:, None], ec, c)
    foot = np.zeros(len(P), F32)
    for q, o in ((.62, .0012), (.05, 0), (-.50, -.0012)): foot = np.maximum(foot, np.exp(-(((z - .1190 - o) - (y - .0530) * q) / .0011) ** 2))
    foot = foot * step(.0535, .057, y) * step(.072, .064, y) * step(.02, .04, x); bag = np.exp(-((z - .1050 - 1.6 * (y - .034) ** 2 / .02) / .0013) ** 2) * np.exp(-((y - .034) / .014) ** 2) * front; c = c * (1 - age * (.40 * foot + .26 * bag))[:, None]
    m = (em < -.5) & (c.max(1) < .25); c = np.where(m[:, None], lin('#8c3630'), c); return c, np.where(em < -.5, .85, ro).astype(F32)


class Old(Head):
    """Dayı: heavy brows, a big grey moustache, full cheeks."""
    MO = Sweep([(.1090, .000, .0700), (.1080, .012, .0692), (.1020, .027, .0640), (.0920, .042, .0545), (.0810, .054, .0425)], V(1, 0, .2), [(.0115, .010, .0130, .0130, 2), (.0135, .010, .0155, .0155, 2), (.0135, .010, .0155, .0155, 2), (.0115, .010, .0125, .0125, 2), (.0040, .005, .0050, .0050, 2)], 30)
    BR = Sweep([(.1030, .0090, .1420), (.1030, .0200, .1462), (.0960, .0360, .1490), (.0820, .0510, .1430)], V(1, 0, 0), [(.0050, .006, .0045, .0045, 2), (.0086, .006, .0074, .0074, 2), (.0084, .006, .0068, .0068, 2), (.0030, .004, .0026, .0026, 2)], 24)
    def almond(h, P): c = AR((0, .0325, .1205)); q = h.fold(P); return Head.almond(h, (q - c) / 1.20 + c) * 1.20
    def _mo(h, P): return h.MO(h.fold(P))
    def _br(h, P): return h.BR(h.fold(P))
    def tufts(h, P, a, b): P = AR(P); return (fbm(np.stack([P[:, 0] * a * .3, P[:, 1] * a, P[:, 2] * b], 1).astype(F32), 1.0, 2, .5, 7) - .5)
    def _moust(h, P, d):
        if not h.f.moust: return d
        d = smin(d, h._mo(P) - .0050 * h.tufts(P, 330, 60), .002); d = smin(d, h._br(P) - .0030 * h.tufts(P, 200, 260), .003); L = h.fold(P); d = smin(d, ellipsoid(L, (.074, .000, .004), (.034, .034, .018)), .022); d = smin(d, ellipsoid(L, (.058, .046, .060), (.026, .020, .028)), .018); return smin(d, ellipsoid(L, (.0880, .0300, .1080), (.0110, .0130, .0060)), .008)
    def skin_colour(h, P, N=None):
        c, r, ro, em = Head.skin_colour(h, P, N); P = AR(P); g = h.tufts(P, 330, 60); hair = lin(h.f.hair); k = step(.0020, .0004, h._mo(P)); c = mixc(c, hair * (.92 + 1.3 * g)[:, None], k); b = step(.0016, .0002, h._br(P)); c = mixc(c, hair * .80 * (.95 + 1.2 * h.tufts(P, 200, 260))[:, None], b); r = r + .0016 * g * k
        y, z, x = np.abs(P[:, 1]), P[:, 2], P[:, 0]; c = mixc(c, hair * .62, step(.045, .015, x) * step(.10, .125, z)); bags = np.exp(-((y - .033) / .015) ** 2 - ((z - .1035) / .0022) ** 2) * (x > .06); c = c * (1 - .22 * bags)[:, None]; stub = step(.066, .05, z + .10 * y) * step(-.02, .01, z) * step(.02, .05, x) * (1 - k); c = mixc(c, c * .72 + np.array((.05, .05, .055), F32), .55 * stub); c, ro = lively(h, P, c, ro, em * (k < .5), '#6e4a2a', 1.15)
        rosy = np.exp(-(y / .017) ** 2 - ((z - .091) / .012) ** 2) * step(.09, .11, x) + .8 * np.exp(-((y - .046) / .016) ** 2 - ((z - .082) / .014) ** 2) * (x > .03); c = mixc(c, c * AR((1.10, .70, .66)), .60 * rosy * (1 - k) * (1 - b))
        v = step(-.034, -.040, z - .25 * np.minimum(x, .05) + .012); c = mixc(c, lin('#e9e4d8') * (.80 + .20 * np.cos(P[:, 1] * 1400))[:, None], v); return c, r, np.where(k + v > .5, .80, ro).astype(F32), 0 * em


def flatcap(h, P, N=None):
    """A soft eight-piece cap: fuller at the back, the crown pulled forward over a short peak."""
    P = AR((P - np.array([0, 0, .175])) @ rot_axis(V(0, 1, 0), math.radians(-4)) + np.array([0, 0, .1665])); z = P[:, 2]; sk = h.skull(P); R = rot_axis(V(0, 1, 0), math.radians(9)); d = ellipsoid(P, (-.004, 0, .202), (.139, .116, .052), R); d = smin(d, ellipsoid(P, (.050, 0, .196), (.085, .090, .036), R), .03); band = smax(sk - .0135, np.abs(z - .1665 - .10 * P[:, 0]) - .0125, .006); d = smin(d, band, .012); d = smax(d, plane(P, (0, 0, .1545), (.10, 0, -1)), .006); az = np.arctan2(P[:, 1], P[:, 0] + .004); r = np.hypot(P[:, 0], P[:, 1])
    d = d + .0016 * bump(np.abs(np.sin(az * 4)), 0, .10) * step(.02, .05, r) * step(.200, .215, z) + .0040 * np.sin(az * 7 + 1.0) * step(.07, .115, r) * step(.235, .19, z) + .003 * np.sin(az * 3 + 2)
    q = P - np.array([.004, 0, .2535], F32); d = np.minimum(d, ellipsoid(q, (0, 0, 0), (.0085, .0085, .0050))); R2 = rot_axis(V(0, 1, 0), math.radians(24)); y = P[:, 1]; b = ellipsoid(P, (.112, 0, .1700), (.058, .080, .0082), R2) + 0 * y; return smin(d, b, .010)


def herring(h, P, N=None, a='#6b6154', b='#3f3a35', c_='#93836a'):
    P = AR(P); A, B, Cc = lin(a), lin(b), lin(c_); u, v = P[:, 1], P[:, 0] + .3 * P[:, 2]; w = .021; t = u / w; zig = np.abs((t % 2) - 1) * w; s = (.5 + .5 * np.sin((v + zig * 1.0) * 2 * math.pi / .0105)); n = fbm(P, 60, 3, .6, 2); c = B + (A - B) * (.42 + .52 * s)[:, None]; line = np.maximum(np.exp(-((((u + .0315) % .063) - .0315) / .0016) ** 2), np.exp(-((((v + .0315) % .063) - .0315) / .0016) ** 2)); c = mixc(c, Cc, .55 * line); az = np.arctan2(P[:, 1], P[:, 0] + .004); seam = bump(np.abs(np.sin(az * 4)), 0, .05) * step(.03, .05, np.hypot(P[:, 0], P[:, 1])) * (P[:, 2] > .20); c = c * (1 - .35 * seam)[:, None] * (.80 + .4 * n)[:, None]; return np.clip(c, .004, .8), n * .0012 + s * .0006, np.full(len(P), .92, F32)


Old.hatf, Old.hat_colour = flatcap, herring


# ---------------------------------------------------------------------------------------------------- cloth
ROW = .1222                                                                      # width of a diamond
def pullunder(hz, k, a='#6e4527', b='#e3d2a8', c_='#a8452a', d_='#33482f', hem=-.07):
    """Hand-knitted sleeveless pullover: rows of diamonds in the old way, ribbed edges, stitches one can count."""
    A, B, Cc, D = lin(a), lin(b), lin(c_), lin(d_)
    def f(Q, X, N):
        P = AR(Q['P']); z = (P[:, 2] - hz) / k; x_, y_ = P[:, 0] / k, P[:, 1] / k; Bt = np.array(BIG); z0 = .34; fr, bk, sd = (float(np.interp(z0, Bt[:, 0], Bt[:, q])) for q in (1, 2, 3)); xo = np.sqrt(np.clip(1 - (y_ / (sd * 1.08)) ** 2, .03, 1)) * np.where(x_ > -.01, fr, -bk); up = step(z0 - .03, z0 + .05, z); az = np.arctan2(P[:, 1], P[:, 0]); az = az + (np.arctan2(y_, xo) - az) * up * (np.abs(az - np.arctan2(y_, xo)) < 1.6)
        u = az * .175 if 'round' not in Q else Q['round']; v = np.where(z > z0, z0 + np.hypot(np.maximum(z - z0, 0), np.clip(np.abs(xo) - np.abs(x_), 0, None) * up), z); n = len(P); e = Q['edge'] / k; g = fbm(P, 90, 2, .5, 3); big = fbm(P, 6, 3, .55, 5); st = .0088; sw = .0098; i, j = np.round(u / sw), np.round(v / st); uu, vv = i * sw, j * st             # the pattern changes from stitch to stitch
        w, h_ = ROW, .172; s, t = np.abs(((uu / w) % 1) - .5) * 2, np.abs(((vv / h_) % 1) - .5) * 2; m = s + t; s2, t2 = np.abs((((uu + w / 2) / w) % 1) - .5) * 2, np.abs((((vv + h_ / 2) / h_) % 1) - .5) * 2; m2 = s2 + t2
        c = np.tile(A, (n, 1)); c = np.where((m < .80)[:, None], B, c); c = np.where((m < .56)[:, None], Cc, c); c = np.where((m < .20)[:, None], B, c); c = np.where((m2 < .62)[:, None], D, c); c = np.where((m2 < .30)[:, None], B * .92, c)
        rib = np.maximum(step(.0170, .0145, e), step(hem + .062, hem + .056, z)); c = mixc(c, A * .82, rib); low = z < hem + .062; arm_ = np.abs(y_) > .112; an = np.arctan2(z - .40, x_ + .005) * .115; al = np.where(z > .50, np.arctan2(y_, x_ + .03) * .085, z * 1.12); rr = .5 + .5 * np.cos(np.where(low, u, np.where(arm_, an, al)) * 2 * math.pi / .0098)
        x, y = u / sw - i, v / st - j; leg = np.exp(-(((np.abs(x) - .24) + .30 * (y - .1)) / .16) ** 2); vst = leg * (1 - .35 * np.abs(2 * y)); hgt = np.where(rib > .5, rr, vst); c = c * np.where(rib > .5, .84 + .26 * hgt, .60 + .55 * hgt)[:, None] * (.86 + .22 * g + .22 * (big - .5))[:, None]; return np.clip(c, .004, .85), hgt * np.where(rib > .5, .0015, .0019) + g * .0004, np.full(n, .93, F32)
    return f


def checked(hz, k, a='#dfe3df', b='#5b84a8', c_='#27405e', hem=-.05, size=.060):
    """Shirt with a small even check and a breast pocket."""
    A, B, Cc = lin(a), lin(b), lin(c_)
    def f(Q, X, N):
        q = W.Cut(Q, hz, k); u, v = q.u / k / size, q.v / k / size
        if 'C' in Q: d = q.P - Q['C']; t = np.cross(Q['E1'], Q['E2']) * np.where(q.P[:, 1:2] > 0, -1, 1); sl = Q['hole'] > 0; u = np.where(sl, np.arctan2((d * Q['E1']).sum(1), (d * Q['E2']).sum(1)) / (2 * math.pi) * 7, q.y / size + .25); v = np.where(sl, (Q['s'] + (d * t).sum(1)) / k / size, q.z / size)      # seven checks round the sleeve, straight along it
        hu, hv = ((u % 1) < .5) * 1., ((v % 1) < .5) * 1.; c = np.tile(A, (q.n, 1)); c = mixc(c, B, .55 * hu); c = mixc(c, B, .55 * hv); c = mixc(c, Cc, .55 * np.maximum(W.line(u % 1, .75, .035), W.line(v % 1, .75, .035)))
        if 'C' in Q: c = mixc(c, A + (B - A) * .48, .85 * step(-.05, -.45, N[:, 2]) * step(.12, .05, np.abs(Q['hole']) / k))      # calm where a raised arm draws the cloth long: below the armhole
        return W.finish(q, c, 0, .84, .14)
    return f


def wool(hz, k, color='#3a3c42', stripe='#6a6c72', belt=True, th=.425):
    """Dark cloth trousers with a thin stripe, worn at the knees; pockets behind."""
    base = W.trousers(hz, k, color)
    c1 = lin(stripe)
    def f(Q, X, N):
        c, h, r = base(Q, X, N); q = W.Cut(Q, hz, k); s = q.s / k; yc = .095 + .07 * np.clip(-q.z / .8, 0, 1); lg = step(-.04, -.10, q.z); u = np.where(lg > .5, np.arctan2(np.abs(q.y) - yc, q.x + .004) * .100, q.az * .165); c = mixc(c, c1, .34 * (np.abs((u / .0205) % 1 - .5) < .055) * (q.z < .095)); worn = np.exp(-((s - th) / .10) ** 2) * step(0, .08, q.x) * (q.z < -.1) + .5 * np.exp(-((q.z + .05) / .10) ** 2) * step(-.03, -.12, q.x); c = mixc(c, c * 1.35 + .008, .45 * worn * (.4 + 1.2 * fbm(q.P, 14, 3, .55, 9)))
        y2 = np.abs(q.y); bp = (q.x < -.02) & (y2 > .035) & (y2 < .130) & (q.z < -.075) & (q.z > -.200); ed = np.minimum(np.minimum(y2 - .035, .130 - y2), np.minimum(-.075 - q.z, q.z + .200)); rim = bp * W.line(ed, .003, .0028); c = mixc(c, c * .42, rim); bt = (np.hypot(y2 - .0825, q.z + .090) < .0070) & (q.x < 0); c = np.where(bt[:, None], lin('#8a7f6b'), c); return c, h - .0020 * rim, r
    return f


class Body(K.Flesh):
    """The body of the spectators; build.side = (heights, factors): narrower at the sides, so that a running arm finds room beside the belly."""
    def __init__(b, fig, J=None, M=None):
        K.Flesh.__init__(b, fig, J, M); q = getattr(fig.r, 'side', None)
        if q: b.rows[:, 2:4] *= np.interp(b.table[:, 0], *q)[:, None]; b.trunk = Sweep(b.axis, b.front, b.rows, 70)
C.Flesh = Body


def armhole(fig, P):
    """Metres outwards from the edge of the armhole (rest pose): < 0 the vest, > 0 the sleeve. It runs from the top of the shoulder straight down and leaves the body in a round bow below the armpit."""
    k = fig.s; sh = fig.J0['upperArmL']; d = (sh[2] - P[:, 2]) / k; y = np.abs(P[:, 1]) / k; t = np.clip((d - .035) / .150, 0, 1.4); return (y - .176 - .012 * np.clip(d, -.08, .05) - .080 * t ** 2.6) / np.sqrt(1 + (1.39 * t ** 1.6) ** 2) * k


def vest(fig, ease=.02, hem_=-.03, neck=(.52, .28, .090, .086), body=(), open_=None, h=.011):
    """Knitted sleeveless pullover: cut like C.top, but the armhole follows armhole() instead of a flat cut that left a shelf below the arm."""
    fl = Body(fig); k = fig.s; J0 = fig.J0; hz = J0['hips'][2]; R = fl.rows.copy(); z = fl.table[:, 0]; R[:, :4] += (ease * k * (1 - .72 * step(.44, .52, z)))[:, None]; B = np.array(body); [R.__setitem__((slice(None), c), np.where(z < .46, np.maximum(R[:, c], np.interp(z, B[:, 0], B[:, j]) * k), R[:, c])) for c, j in ((0, 1), (1, 2), (2, 3), (3, 3))]
    trunk = Sweep(fl.axis, V(1, 0, 0), R, 90); side = lambda P, S: fl.side[S].shoulder(fl.side[S].m(P)) - ease * .5 * k
    def f(P):
        d = smin(trunk(P), fl.torso(P) - ease * .55 * k * (1 - .6 * step(hz + .46 * k, hz + .53 * k, P[:, 2])), .02)
        for S in 'LR': d = smin(d, side(P, S), .05 * k)
        return d
    V_, T = mesh(f, J0['hips'] + V(-.36, -.34, hem_ - .10) * k, J0['hips'] + V(.36, .34, .70) * k, h); V_, T = K.components(V_, T); V_, T = C.clip(V_, T, lambda P: hz + hem_ * k - P[:, 2]); nc = V(-.004, 0, neck[0]) * k + V(0, 0, hz); na, nb_ = (q * max(1, fig.r.neck) for q in neck[2:4])
    V_, T = C.clip(V_, T, lambda P: np.minimum(plane(P, nc, V(neck[1], 0, 1)), np.where(P[:, 2] > hz + .40 * k, (1 + 5 * np.clip(P[:, 2] / k - nc[2] / k, 0, .06) - np.hypot((P[:, 0] + .008 * k - .30 * (P[:, 2] - hz - .50 * k)) / na / k, P[:, 1] / nb_ / k)) * nb_ * k, -1.0)))
    V_, T = C.clip(V_, T, lambda P: np.where(P[:, 2] > hz + .20 * k, armhole(fig, P), -1.0)); V_, T = C.clip(V_, T, lambda P: np.where((P[:, 0] > 0) & (np.abs(P[:, 1]) < .25 * k), open_((P[:, 2] - hz) / k) * k - np.abs(P[:, 1]), -1.0)); V_, T = K.components(V_, T); V_ = C.even(V_, T, f)
    p = C.Pattern(); p.V, p.T, p.field, p.fig, p.kind, p.hz = V_, T, f, fig, 'top', hz; n = len(V_); p.s, p.on = np.zeros(n), np.zeros(n); W0 = C.spine_w(V_[:, 2], J0, np.zeros((n, len(BONES)))); p.W = C.arm_w(V_, J0, W0, p.s, p.on); near = step(.17, .08, np.hypot(V_[:, 0] + .01 * k, V_[:, 1]) / k) * step(hz + .40 * k, hz + .47 * k, V_[:, 2])
    [C._shift(p.W, b, 'chest', near) for b in ('clavL', 'clavR', 'upperArmL', 'upperArmR')]; [C._shift(p.W, 'upperArm' + S, 'chest', .8) for S in 'LR']; return p
C.vest = vest


def sides(p, V_, T, k, on, inner=0.):
    """The sides of the body hang smooth below the arms (no waves across), and at the lowest point of the armhole the cloth lies close to the body instead of standing off. on: where, 0 … 1; inner: metres further in."""
    from scipy import sparse; from scipy.sparse.linalg import splu
    n = len(V_); e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); G = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); G.data[:] = 1; I = sparse.identity(n); S = splu((I + 70 * (I - sparse.diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G)).tocsc()).solve(np.asarray(V_, float))
    y, z = np.abs(V_[:, 1]) / k, (V_[:, 2] - p.hz) / k; N = vnormals(V_, T); X = V_ + N * (((S - V_) * N).sum(1) * on * step(.10, .16, y) * step(.38, .30, z))[:, None]; y = np.abs(X[:, 1]); lim = np.interp(z, [.08, .20, .27, .325, .42], [.30, .241, .232, .220, .30]) * k - inner; X[:, 1] = np.sign(X[:, 1]) * np.where(y > lim, y + (lim + .25 * (y - lim) - y) * on, y); return X


def vest_post(p, V_, T, A):
    """edge: distance to the nearest open edge (ribbed borders) · round: way round the body in units of the reference size, from the middle of front and back to the seam at the side, scaled so
    that both halves meet there in the middle of a diamond · hole: metres from the armhole."""
    P = A['P']; r = np.unique(C.rim(T)); r = r[P[r][:, 2] > p.hz + .05]; A['edge'] = cKDTree(P[r]).query(P)[0]; A['hole'] = armhole(p.fig, P); k = p.fig.s; z = (P[:, 2] - p.hz) / k; az = np.arctan2(np.abs(P[:, 1]), P[:, 0]); q = np.hypot(P[:, 0], P[:, 1]) / k; zs = np.arange(-.03, .345, .02); a = np.linspace(0, math.pi, 73); R = []
    for c in zs: m = np.abs(z - c) < .016; o = np.argsort(az[m]); w = np.interp(a, az[m][o], q[m][o]); R.append(np.convolve(np.r_[w[3:0:-1], w, w[-2:-5:-1]], np.ones(7) / 7, 'valid'))
    R = np.array(R); R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4; d = np.hypot(np.diff(R, axis=1), .5 * (R[1:] if 0 else R)[:, 1:] * (a[1] - a[0]) + .5 * R[:, :-1] * (a[1] - a[0])); L_ = np.concatenate([np.zeros((len(zs), 1)), np.cumsum(d, 1)], 1); h = 36; F_, B_ = L_[:, h:h + 1], L_[:, -1:] - L_[:, h:h + 1]; S_ = np.where(a <= math.pi / 2 + 1e-9, L_ / F_ * 3, 3 + (L_ - F_) / B_ * 2.5) * ROW
    from scipy.interpolate import RegularGridInterpolator as RG; g = RG((zs, a), S_, bounds_error=False, fill_value=None); z0 = .325; x0 = np.where(P[:, 0] > -.01, 1, -1) * np.sqrt(np.clip(1 - (P[:, 1] / k / .215) ** 2, .02, 1)) * np.where(P[:, 0] > -.01, np.interp(z0, zs, R[:, 0]), np.interp(z0, zs, R[:, -1])); a2 = np.arctan2(np.abs(P[:, 1]) / k, x0); t = step(z0 - .04, z0 + .04, z); al = az + (a2 - az) * t * (np.abs(a2 - az) < 1.6); u = g(np.stack([np.clip(z, zs[0], z0), np.clip(al, 0, math.pi)], 1))
    A['round'] = np.abs(u); return sides(p, V_, T, k, 1.)          # (without a sign: the rows are the same on both sides, and nothing jumps at the middle of the back)


def straight_sleeve(p, V_, A, tight=.056, cuff=None):
    """The sleeves sit round the arms and their ends in the turned bands: what hung below the lifted arm in the drape is shared out round it (at a bent elbow it stood off like a hood, with bare skin between it and the band)."""
    X = V_.copy(); J0, J1, k, ua = p.fig.J0, p.fig.J1, p.fig.s, p.fig.l['ua']; s_ = np.asarray(A['s'], float); e = s_[A['on'] > .5].max(); end = (e - ua) + .012 * k; b = np.arange(0, e + .02, .012)
    for S, m in (('L', 1), ('R', -1)):
        i = np.nonzero((A['P'][:, 1] * m > 0) & (A['on'] > .5))[0]; s = s_[i]; a = [np.asarray(J1[n + S], float) for n in ('upperArm', 'foreArm', 'hand')]; g = np.r_[0, np.cumsum([np.linalg.norm(a[1] - a[0]), np.linalg.norm(a[2] - a[1])])]; at = np.linspace(0, g[-1], 200); C_ = np.stack([np.interp(at, g, [q[c] for q in a]) for c in range(3)], 1)
        for _ in range(60): C_[1:-1] = (C_[:-2] + 2 * C_[1:-1] + C_[2:]) / 4
        unit = lambda q: q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12); t_ = unit(np.gradient(C_, axis=0)); L = np.interp(b, [0, ua, e], [0, ua, ua + end]); C, t = [np.stack([np.interp(L, at, q[:, c]) for c in range(3)], 1) for q in (C_, t_)]          # the arm's line and its direction at every ring of the sleeve
        el, u0 = np.asarray(J0['foreArm' + S], float), nrm(np.asarray(J0['hand' + S]) - J0['upperArm' + S]); e1 = nrm(np.cross(u0, [0, 0, 1.])); w = A['P'][i] - el; th = np.arctan2(w @ np.cross(u0, e1), w @ e1); q = ((th + math.pi) / (2 * math.pi) * 16).astype(int) % 16; hat = np.clip(1 - np.abs(s[:, None] - b) / .024, 0, 1); M = np.zeros((len(b), 3)); n = np.zeros(len(b))
        for h in range(16): f = hat * (q == h)[:, None]; o = f.sum(0); M += np.where(o > 0, 1, 0)[:, None] * (f.T @ X[i]) / np.maximum(o, 1e-9)[:, None]; n += o > 0
        ok = n > 13; M[ok] /= n[ok][:, None]; at_ = lambda Z: np.stack([np.interp(s, b[ok], Z[ok][:, c]) for c in range(Z.shape[1])], 1)
        r = X[i] - at_(M); T_ = unit(at_(t)); al = (r * T_).sum(1); r = r - al[:, None] * T_; d = np.linalg.norm(r, axis=1) + 1e-9; mid = lambda z: np.interp(s, b[ok], ((hat.T @ z) / (hat.sum(0) + 1e-9))[ok]); R = mid(d); f = step(ua - .10, e - .035, s) if cuff is None else step(e - cuff - .060 * k, e - cuff + .004 * k, s); w1 = step(.07, .19, s); R = R * (1 - f) + np.minimum(R, tight * k) * f; Y = at_(C) + T_ * (al * (1 - .5 * w1 - .5 * f))[:, None] + r * (1 + (.55 * w1 + .35 * f) * (R / d - 1))[:, None]
        X[i] += (Y - X[i]) * w1[:, None]
    return X


def shirt_post(p, V_, T, A):
    """For his shirt: the middle of the arm, its front and upper side (the check runs along it), and the distance from the edge of the vest's armhole."""
    knit_post(p, V_, T, A); A['hole'] = armhole(p.fig, A['P']); return straight_sleeve(p, sides(p, V_, T, p.fig.s, step(.055, .005, A['hole']), .006), A)


def aunt_post(p, V_, T, A):
    """For her cardigan: the sleeves lie round the arms and their ribbed ends close round the wrists (they hung below a raised arm like a bucket)."""
    knit_post(p, V_, T, A); X = straight_sleeve(p, V_, A, .0355, .062); s_ = np.asarray(A['s'], float); e = s_[A['on'] > .5].max()
    for S, m in (('L', 1), ('R', -1)):                                                                       # a wrist is no round tube: the band keeps five millimetres from the skin all round
        M_, P, _, t = p.fig.a.arm(S, 1); N = M_.normals(P); a, b = (np.asarray(p.fig.J1[n + S], float) for n in ('foreArm', 'hand')); u = nrm(b - a); r = (P - a) - ((P - a) @ u)[:, None] * u; N = N * np.sign((N * r).sum(1).mean()); on = t > .45; i = np.nonzero((A['P'][:, 1] * m > 0) & (A['on'] > .5) & (s_ > e - .13))[0]; j = cKDTree(P[on]).query(X[i])[1]
        X[i] += N[on][j] * np.clip(.005 - ((X[i] - P[on][j]) * N[on][j]).sum(1), 0, .016)[:, None]
    return X


def edge_post(p, V_, T, A):
    """Adds the distance to the nearest open edge (ribbed borders)."""
    r = np.unique(C.rim(T)); r = r[A['P'][r][:, 2] > p.hz + .05]; A['edge'] = cKDTree(A['P'][r]).query(A['P'])[0]; return V_


# ---------------------------------------------------------------------------------------------------- feet: slipper space, x forward from the ankle joint, z = 0 the ground (left foot, y outwards)
def trim(p, d):
    """Cuts a part where d (a number for each point) goes through zero and keeps what is below: a clean edge where a choice of whole triangles leaves teeth and crumbs. All that belongs to the points is mixed along with them."""
    T = np.asarray(p.T); up = d > 0; n = len(p.V); m = up[T]; q = m.sum(1); a, b, new, out = [], [], {}, [T[q == 0]]; w = T[(q == 1) | (q == 2)]; g = m[(q == 1) | (q == 2)]
    def at(i, j):
        e = (min(i, j), max(i, j))
        if e not in new: new[e] = n + len(a); a.append(e[0]); b.append(e[1])
        return new[e]
    more = []
    for t, u in zip(w.tolist(), g.tolist()):
        one = sum(u) == 1; k = u.index(one); i, j, l = t[k], t[(k + 1) % 3], t[(k + 2) % 3]; x, y = at(i, j), at(i, l); more += [(x, j, l), (x, l, y)] if one else [(i, x, y)]
    T = np.concatenate(out + ([np.array(more, int)] if more else [])); a, b = np.array(a, int), np.array(b, int); f = d[a] / (d[a] - d[b])
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; _, c = connected_components(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n + len(a),) * 2), False); T = T[c[T[:, 0]] == np.bincount(c[T[:, 0]]).argmax()]; u, j = np.unique(T, return_inverse=True)
    def mix(v):
        if v is None or not np.ndim(v) or len(v) != n: return v
        v = np.asarray(v); g = f.reshape(-1, *[1] * (v.ndim - 1)); return np.concatenate([v, v[a] * (1 - g) + v[b] * g])[u]
    for k in ('V', 'W', 'keep', 'deep'): setattr(p, k, mix(getattr(p, k, None)))
    p.Q = {k: mix(v) for k, v in p.Q.items()} if isinstance(p.Q, dict) else mix(p.Q); p.T = j.reshape(-1, 3)


LIFT = .024                                                                     # a foot in a slipper stands this much higher
def foot_shape(P, up=.0):
    """The foot in its sock."""
    z = P[:, 2] - up; y = P[:, 1] - .006 * np.sin(np.clip(P[:, 0] / .2, 0, 1) * math.pi); q = np.stack([P[:, 0], y, z], 1); u = smin(ellipsoid(q, (.118, 0, .026), (.082, .046, .029)), ellipsoid(q, (.040, 0, .044), (.088, .040, .048)), .03); u = smin(u, ellipsoid(q, (-.034, 0, .036), (.038, .034, .040)), .022); u = smin(u, capsule(q, (-.012, 0, .06), (-.012, 0, .13), .038, .041), .025); u = smin(u, ellipsoid(q, (.178, -.016, .022), (.026, .020, .019)), .014); return smax(u, .002 - z, .004)


def slipper_solid(P):
    """Plastic house slipper: a thick sole with a raised edge and one wide band over the foot."""
    x, y, z = P[:, 0], P[:, 1] - .006 * np.sin(np.clip(P[:, 0] / .2, 0, 1) * math.pi), P[:, 2]; half = np.interp(x, [-.082, -.05, .0, .06, .12, .165, .205, .222], [.030, .0385, .0385, .0405, .0480, .0490, .0400, .028]); cx = np.clip(x, -.082 + .036, .222 - .044); r2 = np.hypot((x - cx), y) - half; top = LIFT + .010 * step(.06, -.05, x) + .006 * step(.18, .222, x); lowz = .010 * step(.165, .225, x) + .004 * step(-.06, -.085, x)
    a, b = r2 + .006, np.abs(z - (top + lowz) / 2) - (top - lowz) / 2 + .006; d = np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - .006; bed = ellipsoid(np.stack([x, y, z], 1).astype(F32), (.070, 0, top.mean() * 0 + LIFT + .010), (.150, .042, .010)); d = smax(d, -bed, .004)
    P2 = np.stack([x, y, z], 1).astype(F32); f = foot_shape(np.stack([P[:, 0], P[:, 1], z - LIFT + .001], 1).astype(F32)); sh = np.abs(f - .0062) - .0036; c0, c1 = .062 + .10 * np.maximum(0, z - .02) * 1.0, .158 - .10 * np.maximum(0, z - .02); sh = smax(sh, np.maximum(c0 - x, x - c1), .005); sh = smax(sh, .012 - z, .003); sh = sh - .0014 * (np.cos((x - .11) * 2 * math.pi / .019) > .2) * step(.052, .060, z); return smin(d, sh, .006), P2


def slipper_colour(a='#e4641e', b='#8f3410', bed='#f3b27a'):
    A, B, Cc = lin(a), lin(b), lin(bed)
    def f(Q, X, N):
        P = AR(Q); x, y, z = P[:, 0], P[:, 1], P[:, 2]; g = fbm(P, 70, 2, .5, 2); up = N[:, 2] if N.shape[1] == 3 else 0 * x; c = np.tile(A, (len(P), 1)); top = LIFT + .010 * step(.06, -.05, x); side = z < top - .006; c = np.where(side[:, None], B, c); inner = (np.abs(z - top) < .012) & (np.abs(y) < .040); dots = (np.hypot(((x + .5) % .0095) - .00475, ((y + .5) % .0095) - .00475) < .0028); strap = foot_shape(np.stack([x, y, z - LIFT + .001], 1).astype(F32)) > .0005
        on = inner & ~(strap & (z > top + .004)); c = np.where(on[:, None], Cc * (1 - .30 * dots)[:, None], c); tr = (np.abs(((x + .012 * np.abs(((y * 60) % 2) - 1)) / .0125) % 1 - .5) < .17) & (np.abs(y) < .036); c = np.where((z < .004)[:, None], (B * .55) * np.where(tr, .30, 1.15)[:, None], c); c = c * (.86 + .28 * g)[:, None]; dirt = .35 * step(.016, .0, z) * g; c = mixc(c, lin('#8b7a62'), dirt); return np.clip(c, .004, .8), g * .0002 + .0006 * (dots & on), np.full(len(P), .36, F32)
    return f


# ---------------------------------------------------------------------------------------------------- the figure
def shoe_solid(P):
    """Dayı's shoe, a leather slip-on: sole with a real heel, closed toe, low sides and a stiff cap round the heel (he runs in it, and it flies well)."""
    x, z = P[:, 0], P[:, 2]; y = P[:, 1] - .006 * np.sin(np.clip(x / .2, 0, 1) * math.pi); half = np.interp(x, [-.082, -.05, .0, .06, .12, .165, .205, .224], [.030, .0375, .0365, .0385, .0475, .0480, .0395, .027]); cx = np.clip(x, -.082 + .035, .224 - .043); r2 = np.hypot(x - cx, y) - half; arch = .012 * step(-.012, .004, x) * step(.078, .045, x) + .010 * step(.170, .228, x); lowz = np.where(z < 9, arch, 0); top = LIFT + .002
    a, b = r2 + .004, np.abs(z - (top + lowz) / 2) - (top - lowz) / 2 + .004; d = np.minimum(np.maximum(a, b), 0) + np.hypot(np.maximum(a, 0), np.maximum(b, 0)) - .004
    P2 = np.stack([x, y, z], 1).astype(F32); f = foot_shape(np.stack([P[:, 0], P[:, 1], z - LIFT + .001], 1).astype(F32)); sh = np.abs(f - .0056) - .0034; line = np.interp(x, [-.09, -.055, -.015, .035, .070, .088, .100], [.088, .084, .066, .056, .064, .092, .20]); sh = smax(sh, z - line, .004); sh = smax(sh, .012 - z, .003); return smin(d, sh, .004), P2


def shoe_colour(a='#c4631f', b='#3b2216', bed='#e0a05c'):
    A, B, Cc = lin(a), lin(b), lin(bed)
    def f(Q, X, N):
        P = AR(Q); x, y, z = P[:, 0], P[:, 1], P[:, 2]; g = fbm(P, 60, 3, .5, 2); fine = fbm(P, 260, 2, .5, 4); c = np.tile(A, (len(P), 1)); line = np.interp(x, [-.09, -.055, -.015, .035, .070, .088, .100], [.088, .084, .066, .056, .064, .092, .20]); ins = foot_shape(np.stack([x, y, z - LIFT + .001], 1).astype(F32)) < .0050
        crease = np.exp(-((np.abs(((x - .108) / .0125) % 1 - .5)) / .10) ** 2) * step(.098, .106, x) * step(.150, .140, x) * step(.045, .055, z); c = c * (1 - .38 * crease)[:, None]; piping = np.exp(-((z - line + .003) / .0028) ** 2) * (x < .094); c = mixc(c, A * .42, piping); seam = np.exp(-((np.abs(x + .012 + .15 * (z - .04))) / .0013) ** 2) * (z > LIFT) * (z < line); c = mixc(c, A * .35, seam); c = np.where((ins & (z > LIFT - .002))[:, None], Cc * .62, c)
        sole = z < LIFT - .001; welt = (z >= LIFT - .004) & (z < LIFT + .003) & ~ins; c = np.where(welt[:, None], Cc * .34, c); c = np.where((sole & ~welt)[:, None], B, c); under = N[:, 2] < -.6 if N.shape[1] == 3 else z < .002; tread = (np.abs((x / .0085 + .5 * np.abs((y / .018) % 2 - 1)) % 1 - .5) < .20); c = np.where((under & sole)[:, None], B * np.where(tread, .75, 1.7)[:, None], c)
        c = c * (.80 + .34 * g + .10 * (fine - .5))[:, None]; scuff = .30 * step(.55, .75, g) * (~sole) * step(.170, .215, x); c = mixc(c, Cc, scuff); dirt = .30 * step(.014, .0, z) * g; c = mixc(c, lin('#8b7a62'), dirt); return np.clip(c, .004, .8), .0004 * fine - .0007 * piping - .0006 * seam - .0007 * crease, np.where(sole, .85, .42).astype(F32)
    return f


def limb_frames(fig):
    """Direction of fingers, little finger side and back of the hand in the bind pose, in game axes."""
    g = lambda v: [round(float(q), 4) for q in (v[0], v[2], -v[1])]; return {S: [g(a) for a in fig.grip[S]] for S in 'LR'}


class Short(K.Figure):
    """The skeleton of the spectators with other proportions: length of the legs, height of the head over the shoulders (metres at 1.80 m)."""
    def __init__(s, r, pose, leg=1.0, head=0.0):
        s.r, s.pose = r, pose; k = s.s = r.height / 1.80; J = s.J0 = {}; s.ank = .085 * k; w = s.ank + (.925 * k - s.ank) * leg; J['hips'] = V(0, 0, w)
        for n, x, z in (('spine1', 0, .098), ('spine2', .003, .218), ('chest', -.004, .350), ('neck', -.010, .524 + .4 * head), ('head', .022, .630 + head)): J[n] = V(x * k, 0, w + z * k)
        s.l = dict(ua=.292 * k, fa=.252 * k, th=.425 * k * leg, sh=.420 * k * leg)
        for S, m in (('L', 1), ('R', -1)):
            f = V(1, m, 1); sh = V(-.006 * k, .180 * k * r.shoulder, w + .488 * k); J['clav' + S] = V(.012 * k, .030 * k, w + .492 * k) * f; o = math.radians(pose['arm' + S].get('rest', pose.get('rest', 42))); u = nrm(V(.10, math.sin(o), -math.cos(o))); wr = sh + u * (s.l['ua'] + s.l['fa']) * .985 + V(.045, 0, 0) * k; el, wr = K.two_bone(sh, wr, s.l['ua'], s.l['fa'], V(-1, -.1, -.2)); J['upperArm' + S], J['foreArm' + S], J['hand' + S] = sh * f, el * f, wr * f
            hp = V(0, .092 * k * r.hip, w); an = V(-.012 * k, .155 * k, s.ank); kn, an = K.two_bone(hp, an, s.l['th'], s.l['sh'], V(1, .1, 0)); J['thigh' + S], J['shin' + S], J['foot' + S], J['toe' + S] = hp * f, kn * f, an * f, (an + V(.13, .01, -.055) * k) * f
        s.G0 = s._limb_frames(s.J0, None); s.G = s._solve(pose); s.G1 = s.G


class Figure3(Person):
    """A person with bones. The clothes fall in the bind pose, a middle stance (elbows and knees a little bent), so that running and sitting both stay clean."""
    def __init__(s, d, **k):
        import kit_crowd_people as KP
        s.rig = None; old, KP.Figure = KP.Figure, lambda r, p: Short(r, p, *d.get('short', ()))
        try: Person.__init__(s, d, **k)
        finally: KP.Figure = old
    def world(s, P): return np.asarray(P, float)
    def move(s, V_, arm=None): return None
    HEAD = Head
    def garment(s, kind, cut, col, floor=.16, front=0, low=None, **k):
        n = len(s.parts); s._cut = dict(cut, no_sleeves=True) if kind == 'vest' else cut; Person.garment(s, kind, cut, col, **k)
        for p in s.parts[n:]:
            p.floor = floor; p.panel = s.panels(p) if p.name in ('trousers', 'top', 'vest') else None
            if front or low is not None and p.name == 'top':                              # under an open cardigan only the strip that shows, under a vest nothing below `low` (its hem looked out at the sides): the rest cannot come through
                if front: z = (p.V[:, 2] - s.hz) / s.k; trim(p, np.maximum(.015 - .100 * step(.40, .47, z) - p.V[:, 0], np.abs(p.V[:, 1]) - front * s.k * (1 + .5 * step(.33, .42, z)))); continue          # over the shoulders as far as the nape
                m = (p.Q['on'] > .5) | (p.Q['P'][:, 2] > s.hz + low * s.k); T = p.T[m[p.T].all(1)]; u, j = np.unique(T, return_inverse=True); c = lambda a: np.asarray(a)[u] if a is not None and np.ndim(a) and len(a) == len(m) else a; p.V, p.T, p.W, p.keep, p.deep = c(p.V), j.reshape(-1, 3), c(p.W), c(p.keep), c(p.deep); p.Q = {q: c(a) for q, a in p.Q.items()} if isinstance(p.Q, dict) else c(p.Q)

    def panels(s, p):
        """The pieces a tailor would cut: legs and body front and back, each sleeve in two halves. → function(points) → number"""
        J = s.fig.J1; tr = cKDTree(p.V); on = np.asarray(p.Q['on']) if isinstance(p.Q, dict) and 'on' in p.Q else np.zeros(len(p.V)); legs = p.name == 'trousers'; pts = sorted([(J[n + 'L'][2], J[n + 'L'][0]) for n in ('foot', 'shin', 'thigh')]) if legs else sorted([(J[n][2], J[n][0]) for n in ('hips', 'spine2', 'chest', 'neck')]); zs, xs = [q[0] for q in pts], [q[1] for q in pts]
        def f(c):
            front = c[:, 0] > np.interp(c[:, 2], zs, xs) + (0 if legs else .01); left = c[:, 1] > 0
            if legs: return 1 + front + 2 * left
            sl = on[tr.query(c)[1]] > .5; g = 1 + front.astype(int)
            for S, m in (('L', 1), ('R', -1)): a, b = J['upperArm' + S], J['hand' + S]; u = nrm(b - a); w = c - a; w = w - (w @ u)[:, None] * u; k = sl & (c[:, 1] * m > 0); g = np.where(k, 3 + (m < 0) * 2 + (w @ np.cross(u, V(0, m, 0)) > 0), g)
            return g
        return f

    def bones(s):
        J, r = s.J, Rig(); par = dict(K.PARENT); order = ['hips', 'spine1', 'spine2', 'chest', 'neck', 'head'] + [n + S for S in 'LR' for n in ('clav', 'upperArm', 'foreArm', 'hand')] + [n + S for S in 'LR' for n in ('thigh', 'shin', 'foot', 'toe')]
        for n in order: r.bone(n, par.get(n), J[n])
        k = s.k * s.d['build'].hand * .98
        for S in 'LR':
            H = K.Hand(1.0); H.FING = [(a, b, c, e) for a, b, c, e in K.Hand.FING]; ang = K.FINGERS[s.d.get('fingers', {}).get(S, 'relax')]; Q = [H.chain(i, ang[i])[0] for i in range(4)]; R = np.stack(s.fig.grip[S], 1); w = lambda q: J['hand' + S] + R @ q * k; r.bone('fin' + S, 'hand' + S, w(np.mean([q[0] for q in Q], 0) - V(.004, 0, 0))); r.bone('tip' + S, 'fin' + S, w(np.mean([q[1] for q in Q], 0))); r.bone('thumb' + S, 'hand' + S, w(K.Hand.THUMB_OPEN[1])); s.fing = getattr(s, 'fing', {}); s.fing[S] = Q
        o, R = s.fig.head_frame(); g = s.k * s.d['face'].size; s.hp = lambda p: o + R @ (np.asarray(p, float) * g); r.bone('jaw', 'head', s.hp((.004, 0, .066))); r.bone('cap', 'head', s.hp((-.02, 0, .165))); r.bone('belly', 'spine1', V(J['spine1'][0] * .6 + .03, 0, J['spine1'][2] + .015))
        for S, m in (('L', 1), ('R', -1)): r.bone('brow' + S, 'head', s.hp((.070, .030 * m, .140))); r.bone('flap' + S, 'shin' + S, J['shin' + S] * .45 + J['foot' + S] * .55)
        s.more_bones(r)
        import folk_anatomy as FA; s.a = s.fig.a = FA.Anatomy(s.d, s.fig, s.k); s.a.bones(r); return r
    def more_bones(s, r): pass

    def add(s, name, V_, T, Q, col, tris, keep=None, arm=None, dens=1.0, soft=0.0, move=None, W=None):
        if s.rig is None: s.rig = s.bones()
        if name == 'inside': return None                                                    # the game draws both sides
        p = Part(name, V_, T, Q, col, tris, keep, None, dens=dens, soft=0.0); p.W = s.weights(name, p) if W is None else W; p.deep = s.under(name, p); s.parts.append(p); return p
    def extra_collar(s, p, color, tris=90, up=.034, down=.045, spread=.75, r=.071, col=None, z=.522, point=.022):
        """Shirt collar: a stand, folded over, whose two ends are sewn shut (the leaf lies on the stand there, so nobody looks between them)."""
        k = s.k; n = 64; e_ = math.pi - spread * .30; t = np.linspace(-e_, e_, n); fr = step(1.6, 2.9, np.abs(t)); shut = step(0, .16, e_ - np.abs(t)); rows = [(r, -.014, 0), (r + .001, up * .5, 0), (r + .003, up, 0), (r + .008, up + .004, 0), (r + .014, up - .004, 0), (r + .020, up * .45, .3), (r + .025, -down * .35 + up * .2, .7), (r + .030, -down * .62 + up * .2, 1.0)]; P = []
        for j, (q, zz, e) in enumerate(rows): b = r + .003 + .0012 * max(j - 2, 0); q = q if j < 3 else b + (q - b) * shut; rr = q + .004 * fr * e; P.append(np.stack([-np.cos(t) * rr * 1.04 + .30 * zz + fr * e * .012 - .006, np.sin(t) * rr * (1 + .10 * fr * e), z + zz + .0168 * np.cos(t) - fr * e * point], 1))
        P = np.stack(P) * k + V(0, 0, s.hz); m = len(rows); I = np.arange(m * n).reshape(m, n); q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4); T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); X = s._carry(P.reshape(-1, 3), .5); N = vnormals(X, T); a = np.arange(m * n) // n; o = X - X[a < 3].mean(0); o[:, 2] = 0
        if (N * o)[a > 5].sum() < 0: T = T[:, ::-1]
        X2, T2, A = C.hem(X, T, P.reshape(-1, 3), depth=.004, thick=.003); n_ = len(A); f = W.plain(color, .84, .12) if col is None else getattr(W, col[0])(s.hz, s.k, **col[1]); s.add('collar', X2, T2, dict(P=A, s=np.zeros(n_), on=np.zeros(n_)), f, tris, keep=np.full(n_, .8)); st = X[a < 3]; r1 = X[a == 1]; sl = np.polyfit(r1[:, 0], r1[:, 2], 1)[0]; xm = r1[:, 0].mean(); zz, c, R = [], [], []
        for j in range(3): q = X[a == j]; x = (q[:, 0].max() + q[:, 0].min()) / 2; zz.append(float((q[:, 2] - sl * (q[:, 0] - xm)).mean())); c.append(x); R.append(np.percentile(np.hypot(q[:, 0] - x, q[:, 1]), 15) - .0045)
        s.a.ring = sl, xm, np.concatenate([[zz[0] - .20, zz[0] - .03], zz, [zz[-1] + .012, zz[-1] + .05]]), np.array([c[0] - .02, c[0], *c, c[-1], c[-1]]), np.array([R[0] * .6, R[0] * .94, *R, R[-1] * 1.05, .5])

    def thing_watch(s, S='L', t=.89):
        """An old wrist watch: leather strap close round the wrist, steel case, cream dial with hands."""
        a = s.a; _, P, _, q = a.arm(S, 1); c = P[np.abs(q - t) < .02].mean(0); ax = a.hand[S]['a1']; j = a.hand[S]['joint']; kn = np.mean([j[f, 0] for f in (1, 2, 3, 4)], 0); tp = np.mean([j[f, 3] for f in (1, 2, 3, 4)], 0); b = kn - tp; b = nrm(b - ax * (b @ ax)); e = np.cross(ax, b); n = 24; w = P[np.abs(q - t) < .05] - c; w = w[np.abs(w @ ax) < .009]; an = np.arange(n) / n * 2 * math.pi; D = np.cos(an)[:, None] * b + np.sin(an)[:, None] * e; r = (w @ D.T).max(0); X, Q, T = [], [], []
        for h, o in ((-.0085, -.0006), (-.0080, .0022), (.0080, .0022), (.0085, -.0006)): X.append(c + D * (r + o)[:, None] + ax * h); Q.append(np.stack([np.zeros(n), an * .03, np.full(n, h), np.zeros(n)], 1))
        f = c + b * (r[0] + .0015)
        for rr, h, ty in ((.0190, -.001, 1), (.0190, .0050, 1), (.0162, .0062, 1), (.0160, .0062, 2), (.0004, .0066, 2)): X.append(f + b * h + (np.cos(an)[:, None] * ax + np.sin(an)[:, None] * e) * rr); Q.append(np.stack([np.full(n, ty), np.cos(an) * rr, np.sin(an) * rr, np.zeros(n)], 1))
        i = np.arange(n); i1 = (i + 1) % n
        for g in (0, 1, 2, 4, 5, 6, 7): p, q_ = g * n, (g + 1) * n; T += [np.stack([p + i, p + i1, q_ + i1], 1), np.stack([p + i, q_ + i1, q_ + i], 1)]
        X, Q, T = np.concatenate(X), np.concatenate(Q), np.concatenate(T); N = vnormals(X, T); o = X - np.where((np.arange(len(X)) < 4 * n)[:, None], c, f - b * .02); o = o - np.where((np.arange(len(X)) < 4 * n)[:, None], (o @ ax)[:, None] * ax, 0); lo = (np.arange(len(X)) < 4 * n); [T.__setitem__(slice(None), np.where((lo[T].all(1) == z)[:, None], T[:, ::-1], T)) for z in (True, False) if (N * o)[lo == z].sum() < 0]
        def col(Q, X, N):
            ty, x, y = Q[:, 0], Q[:, 1], Q[:, 2]; m = len(Q); rd, aa = np.hypot(x, y), np.arctan2(y, x); c = np.tile(lin('#4b2d1b'), (m, 1)) * (1 - .35 * (np.abs(np.abs(y) - .0062) < .0007) * (ty < .5))[:, None]; c = np.where((ty > .5)[:, None], lin('#b4b1a8'), c); d = ty > 1.5; tick = (np.abs(np.sin(aa * 6)) * rd < .0009) & (rd > .0118) & (rd < .0145); hand = lambda t, l: (np.abs(x * math.sin(t) - y * math.cos(t)) < .0006) & (x * math.cos(t) + y * math.sin(t) > -.002) & (x * math.cos(t) + y * math.sin(t) < l); k = np.tile(lin('#efe7d2'), (m, 1)); k = np.where((tick | hand(.5, .0125) | hand(2.4, .0085))[:, None], lin('#2a2420'), k); c = np.where(d[:, None], k, c); return c.astype(F32), np.zeros(m, F32), np.where(ty > .5, .28, .7).astype(F32)
        s.add('watch', X, T, Q, col, 150, keep=np.full(len(X), .9), W=s.rig.one(len(X), 'foreArm' + S), dens=1.4)

    SHOE, PAINT = staticmethod(slipper_solid), staticmethod(slipper_colour)
    HEM, INNER = -.030, lambda s: not s._cut.get('no_sleeves')
    def under(s, name, p):
        """Metres that a cloth under another one is pushed away from the lens (depth only): folds that rub through stay hidden."""
        if name == 'trousers': return .024 * step(s.HEM - .025, s.HEM + .012, (p.Q['P'][:, 2] - s.hz) / s.k)
        if name == 'leg': return .060 * step(.105, .130, p.Q[:, 2])
        if name == 'top' and s.INNER(): return .013 * (1 - p.Q['on']) * step(s.hz + .57 * s.k, s.hz + .53 * s.k, p.Q['P'][:, 2])
        return None

    # ---- weights
    def body_w(s, p):
        """Weights of a garment, painted on its cutting pattern."""
        r = s.rig; W0 = p.W.copy()
        if p.kind == 'legs':
            W0 = spine_w(p.V[:, 2], s.fig.J0, np.zeros((len(p.V), len(BONES)))); leg_w(p.V, s.fig.J0, W0, None, p.s)
            for S, m in (('L', 1), ('R', -1)):
                W0[:, K.BI['shin' + S]] += W0[:, K.BI['foot' + S]]; W0[:, K.BI['foot' + S]] = 0; J = [np.asarray(s.fig.J0[n + S], float) for n in ('foot', 'shin', 'thigh')]; a, b = K.BI['thigh' + S], K.BI['shin' + S]; L1 = np.linalg.norm(J[1] - J[2]); k = s.k
                hollow = step(.005, -.045, (p.V[:, 0] - np.interp(p.V[:, 2], [q[2] for q in J], [q[0] for q in J])) / k); t = (W0[:, a] + W0[:, b]) * (p.V[:, 1] * m > 0); q = step(L1 - (.070 + .060 * hollow) * k, L1 + (.062 + .060 * hollow) * k, p.s); W0[:, b] = t * q; W0[:, a] += np.where(p.V[:, 1] * m > 0, t * (1 - q) - W0[:, a], 0)      # in the hollow of the knee the bend is spread over two hands' breadths: no edge of the shin pushed into the thigh
        O = r.zero(len(p.V))
        for i, b in enumerate(BONES): O[:, r.ix[b]] = W0[:, i]
        if s._cut.get('no_sleeves'):
            for S in 'LR': r.shift(O, 'upperArm' + S, 'clav' + S, .80); r.shift(O, 'clav' + S, 'chest', .45)
        elif p.kind == 'top':                                                             # below the armhole the shirt stays with the body
            for S in 'LR': i = r.ix; c = O[:, i['upperArm' + S]] * .75 * (1 - step(.30, .95, p.on)); O[:, i['upperArm' + S]] -= c; O[:, i['chest']] += c
        return O / np.maximum(O.sum(1, keepdims=True), 1e-9)
    def bellyw(s, P0):
        """How much a point (rest pose) hangs on the belly."""
        z, x = (P0[:, 2] - s.hz) / s.k, P0[:, 0] / s.k; return .80 * np.exp(-((z - .13) / .105) ** 2) * step(-.01, .10, x)
    def weights(s, name, part):
        r, P, Q = s.rig, part.V, part.Q
        if name in ('top', 'vest', 'trousers', 'skirt', 'inside', 'cuff') and hasattr(s, 'last'):
            p = s.last
            if not hasattr(p, 'BW'): p.BW = s.body_w(p); p.tree = cKDTree(p.V)
            W_ = near_w(p.tree, p.BW, Q['P']); b = s.bellyw(Q['P']) * (1 - Q['on'] * (p.kind == 'top')); i = r.ix
            for n in ('hips', 'spine1', 'spine2'): c = W_[:, i[n]] * b; W_[:, i[n]] -= c; W_[:, i['belly']] += c
            if p.kind == 'legs': s.legs_w = cKDTree(P), W_
            elif hasattr(s, 'legs_w'): t = (step(.03, -.07, (Q['P'][:, 2] - s.hz) / s.k) * (1 - Q['on']))[:, None]; W_ = W_ * (1 - t) + near_w(s.legs_w[0], s.legs_w[1], P) * t                 # a hem over the hips goes with the trousers below it
            if p.kind == 'legs':
                for S in 'LR': r.shift(W_, 'shin' + S, 'flap' + S, .85 * step(.35, .95, (Q['s'] - s.fig.l['th']) / s.fig.l['sh']))
            return s.more_w(name, part, W_)
        if name == 'collar': t = step(s.hz + .47 * s.k, s.hz + .60 * s.k, Q['P'][:, 2]) * .5; W_ = r.zero(len(P)); W_[:, r.ix['neck']] = t; W_[:, r.ix['chest']] = 1 - t; return W_
        if name in ('head', 'hair', 'hat', 'collar'): return s.head_w(name, part)
        if name == 'hand':
            S = 'L' if np.median(P[:, 1]) > 0 else 'R'; W_ = r.zero(len(P)); i = r.ix; x = Q[:, 0]; u = nrm(s.J['foreArm' + S] - s.J['hand' + S]); L_ = np.linalg.norm(s.J['foreArm' + S] - s.J['hand' + S]); t = (P - s.J['hand' + S]) @ u / L_; h = step(-.045, .010, x); W_[:, i['hand' + S]] = h; el = step(.80, 1.15, t); W_[:, i['foreArm' + S]] = (1 - h) * (1 - el); W_[:, i['upperArm' + S]] = (1 - h) * el
            d = np.full((4, len(P)), 9.); a = np.zeros((4, len(P)))
            for f, q in enumerate(s.fing[S]):
                from rider_a_sdf import nearest_on_polyline; q = [q[0] - V(.020, 0, 0)] + list(q); d[f], a[f] = nearest_on_polyline(AR(Q), q)
            f = d.argmin(0); a = a[f, np.arange(len(P))]; th = nearest_on_polyline(AR(Q), K.Hand.THUMB_OPEN); near_t = (th[0] < d.min(0)) & (Q[:, 1] < -.02); fin = step(.45, 1.35, a) * ~near_t * (x > .05); tip = step(1.65, 2.35, a) * fin; W_[:, i['fin' + S]] = fin - tip; W_[:, i['tip' + S]] = tip; tw = step(.55, 1.45, th[1]) * near_t; W_[:, i['thumb' + S]] = tw; W_[:, i['hand' + S]] *= (1 - fin) * (1 - tw); return W_
        raise KeyError(name)
    def more_w(s, name, part, W_): return W_
    def head_w(s, name, part):
        r = s.rig; i = r.ix; Q = part.Q if part.Q.shape[1] == 3 else part.Q[:, :3]; W_ = r.zero(len(Q)); z, x, y = Q[:, 2], Q[:, 0], np.abs(Q[:, 1])
        if name == 'hat': W_[:, i['cap']] = 1; return W_
        n = step(.045, -.045, z - .20 * np.minimum(x, .05) + .01); c = step(-.075, -.125, z); W_[:, i['head']] = 1 - n; W_[:, i['neck']] = n * (1 - c); W_[:, i['chest']] = n * c
        if name == 'hair': return W_
        j = step(.066, .052, z + .10 * (.08 - x)) * step(.015, .050, x) * step(-.02, .0, z) * step(.072, .058, y); jaw = j * (1 - n); W_[:, i['jaw']] = jaw; W_[:, i['head']] -= jaw
        for S, m in (('L', 1), ('R', -1)): b = .9 * np.exp(-((y - .030) / .024) ** 2 - ((z - .1475) / .012) ** 2) * (Q[:, 1] * m > 0) * step(.05, .08, x); W_[:, i['brow' + S]] = b * (1 - n); W_[:, i['head']] -= b * (1 - n)
        return np.maximum(W_, 0)

    # ---- body
    def body(s):
        d = s.d
        for w in d['wear']: s.garment(**w)
        s.head(); s.hands(); s.feet()
        for p in d.get('things', ()): getattr(s, 'thing_' + p[0])(*p[1:])

    def head(s):
        """Only what is worn on the head: the head itself comes from folk_anatomy.py."""
        f, lo, hi, col, q = s.hat(); s.hat_f = f; A, T = mesh(f, V(*lo) + s.a.HJ, V(*hi) + s.a.HJ, .0036); Q = q(A); s.add('hat', A, T, Q, col, s.d['tris'].get('hat', 900), dens=s.d.get('hat_dens', 1.25), keep=getattr(f, 'keep', lambda Q: None)(Q)); s.over()
    def over(s): pass
    def hands(s): pass

    def feet(s):
        d = s.d; t = d.get('tris', {}); so, sk = lin(d['socks'][0]), lin(d['socks'][1]); up = LIFT if d.get('slippers', True) else 0
        def sock(Q, X, N): P = AR(Q); g = fbm(P, 90, 2, .5, 3); rib = .5 + .5 * np.sin(np.arctan2(P[:, 1], P[:, 0] + .012) * 26); z = P[:, 2]; c = np.tile(so, (len(P), 1)); c = mixc(c, sk, 1.0 * ((P[:, 0] > .150) | ((P[:, 0] < -.030) & (z < .075)))); c = mixc(c, sk, 1.0 * (np.abs(z - .205) < .009)); hh = np.where(z > .10, rib, .5 + .5 * np.sin((P[:, 0] + z) * 900)); hh = hh if d.get('rib') is None else .45 + .45 * hh; return np.clip(c * (.72 + .36 * hh)[:, None] * (.85 + .3 * g)[:, None], .004, .8), d.get('rib', .0014) * hh, np.full(len(P), .92, F32)
        for S, m in (('L', 1), ('R', -1)):
            R = s.fig.G['foot' + S]; k = s.k; o = s.J['foot' + S] - R @ V(0, 0, s.fig.ank); loc = lambda P: AR(((P - o) @ R) / k * [1, m, 1]); M = lambda A: (A * [k, m * k, k]) @ R.T + o; an, kn = s.J['foot' + S], s.J['shin' + S]; low = -up
            def leg(P): X = M(P); d_ = foot_shape(P, low) if not d.get('toes') else smin(foot_shape(P, low), ellipsoid(AR(P - [0, 0, low]), (.152, .002, .023), (.050, .045, .023)), .012); l = s.fl.leg(X, S) / k + .004; return smin(np.where(P[:, 2] < .05, 1, l), d_, .03)
            A, T = mesh(leg, V(-.13, -.10, low - .01), V(.24, .10, .34), .0046); u = nrm(kn - an); A, T = C.clip(A, T, lambda P: plane(P, AR(loc((an + u * .155 * k)[None]))[0], AR(((u @ R) * [1, m, 1]).astype(F32)))); A, T = K.components(A, T); B = M(A); W_ = s.rig.zero(len(B)); i = s.rig.ix; f = step(.150, .070, A[:, 2] - low + .10 * np.minimum(A[:, 0], 0)); toe = step(.085, .135, A[:, 0]) * f * .9; W_[:, i['foot' + S]] = f - toe; W_[:, i['toe' + S]] = toe; W_[:, i['shin' + S]] = 1 - f
            s.add('leg', B, T if m > 0 else T[:, ::-1], A - [0, 0, low], sock, t.get('leg', 210), dens=.8, W=W_).whole = True; f2 = lambda P: s.SHOE(P)[0]
            if up: A, T = mesh(f2, V(-.10, -.07, -.012), V(.24, .07, .10), .0036); B = M(A - [0, 0, up]); s.add('slipper', B, T if m > 0 else T[:, ::-1], A, s.PAINT(*d.get('slipper', ())), t.get('slipper', 250), dens=.9, W=s.rig.one(len(B), 'slip' + S))

    def solid3(s, name, f, lo, hi, col, tris, bone, h=.005, at=(0, 0, 0), dens=.8):
        A, T = mesh(f, lo, hi, h); return s.add(name, A + np.asarray(at), T, A, col, tris, dens=dens, W=s.rig.one(len(A), bone))


# ---------------------------------------------------------------------------------------------------- Dayı
def wide(): return dict(to=(.150, .345, -.345), pole=(-1, .42, -.25), x=(.42, -.12, -.9), z=(.35, 1, .25), rest=46)              # arms away from the body: the vest falls without them (higher up the sleeves hang below the arm and stand off at a bent elbow)
STANCE = dict(hips=(0, 0, .045, 0, 3, 0), spine=(4, 0, 0), head=(-2, 0, 0), rest=46, footL=(-.02, .135, 8), footR=(-.02, .135, 8))
def easy(m=1): return dict(to=(.17, .20, -.385), pole=(-1, .55, -.1), x=(.42, -.12, -.9), z=(.35, 1, .25), rest=46)
BIG = ((-.2, .205, .158, .186), (0, .238, .158, .194), (.1, .256, .148, .204), (.2, .236, .138, .203), (.3, .182, .132, .192), (.45, .122, .115, .165))
DAYI = dict(build=Build(height=1.66, shoulder=1.08, hip=1.10, chest=1.14, waist=1.26, muscle=.95, fat=1.20, neck=1.10, limb=1.12, hand=1.16, stoop=5), face=Face(age=.85, skin='#c98f68', hair='#b9b4aa', style='bald', hat='flatcap', moust=1, nose=1.42, jaw=1.12, full=1.5, open=.55, smile=.35, brow=0, seed=71, size=1.34), short=(.86, -.050),
            pose=dict(STANCE, armL=wide(), armR=wide()), fingers=dict(L='relax', R='relax'), bare=.235, socks=('#ddd3bd', '#a8483a'), slipper=('#b45a1e', '#38200f', '#d99a58'),
            wear=[dict(kind='trousers', cut=dict(ease=.022, leg=((0, .126), (.5, .112), (1, .087), (1.5, .072), (2, .062)), cuff=1.76, waist=.13), col=('wool', {}), tris=1450, long=1.02, around=1.04, soft=6e-6, pins='waist', dens=.95),
                  dict(kind='top', low=.11, cut=dict(ease=.016, hem_=.01, cuff=1.34, sleeve=((0, .088), (.5, .076), (1, .068), (1.35, .056), (2, .05)), neck=(.522, .27, .080, .076), body=BIG), col=('checked', {}), tris=1250, floor=.55, long=1.03, around=1.0, bend=3e-6, soft=6e-6, pins='neck cuff', post=shirt_post, extra=[('collar', '#c3cdd2', 170, .040, .052, .34, .078, ('checked', {}), .512, .040), ('roll',)]),
                  dict(kind='vest', cut=dict(ease=.026, hem_=-.030, neck=(.52, .28, .090, .086), body=[(z, f + .012, b + .012, w + .010) for z, f, b, w in BIG], open_=lambda z: -.006 + .40 * (z - .31).clip(0)), col=('pullunder', dict(hem=-.030)), tris=1150, long=.985, around=1.0, bend=6e-6, soft=8e-6, pins='neck=900,.13,.42 all=420 hem=700,.02', post=vest_post, dens=1.15)],
            tris=dict(hat=1650, leg=210, slipper=350), things=[('cloth',), ('stool',), ('glass',), ('watch',)],
            # who he is under his cap (tools/human): strong nose with a hump, heavy brows, bags and laughing lines, three days without a shave
            human=dict(sex='m', age=62, muscle=.45, weight=.74, height=1.66, look=dict(nose_hump=.55, nose_scale_horiz=.45, nose_scale_vert=.25, nose_volume=.45, nose_point_width=.3, cheek_volume=.45, head_fat=.30, head_square=.15, chin_width=.25, ear_scale=.45, ear_wing=.25, ear_lobe=.3, eye_bag=.35, eye_scale=.48, mouth_laugh_lines_out=.5, neck_double=.3), mood={'smile': .62, 'eyebrows-up': .32}),
            skin=dict(tone='#cf9c78', hair='#a09b91', beard=.27, beard_color='#c2bdb4', brows=dict(thick=1.5, density=1.2), scalp=1., wrinkles=.50, red=1.95, blotch=.55, spots=.08, seed=4, shade=.12), iris='#5f4326', locks='#b9b4aa', head=1.12, hand=1.10, arm=1.10, sleeve=.20,
            skin_tris=dict(head=3700, arm=1750))
DAYI['build'].side = ((-.095, -.05, 0, .06, .12, .19, .26, .33, .39, .44, .48), (.96, .94, .92, .93, .85, .865, .915, .90, .88, .92, 1))
def knit_post(p, V_, T, A):
    """For a knitted cardigan: the distance to the open edge in front, and for the sleeves the middle of the arm, its front and its upper side: the columns of stitches run along it."""
    P, s, r = A['P'], A['s'], np.unique(C.rim(T)); b = r[A['on'][r] < .5]; b = b[P[b, 2] > P[b, 2].min() + .02]; A['edge'] = cKDTree(P[b]).query(P)[0]; n = len(P); A['C'], A['E1'], A['E2'], A['R'] = np.zeros((n, 3)), np.tile(V(1, 0, 0), (n, 1)), np.tile(V(0, 0, 1), (n, 1)), np.full(n, .07)
    for m in (1, -1):
        i = P[:, 1] * m > 0; j = np.nonzero(i & (A['on'] > .97))[0]; q = np.floor(s[j] / .02).astype(int); u, k, c = np.unique(q, return_inverse=True, return_counts=True); mid = np.stack([np.bincount(k, P[j, a]) / c for a in range(3)], 1); at = (u + .5) * .02; w = np.sqrt(c) * (c > 12); f = [np.polyfit(at, mid[:, a], 2, w=w) for a in range(3)]; rad = np.bincount(k, np.linalg.norm(P[j] - mid[k], axis=1)) / c; fr = np.polyfit(at, rad, 2, w=w)
        one = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True); t = one(np.stack([np.polyval(np.polyder(g), s[i]) for g in f], 1)); x = one(V(1, 0, 0) - t * t[:, :1]); A['C'][i] = np.stack([np.polyval(g, s[i]) for g in f], 1); A['E1'][i] = x; A['E2'][i] = m * np.cross(x, t); A['R'][i] = np.clip(np.polyval(fr, s[i]), .03, .12)
    return V_


def cardigan(hz, k, color='#a03c50', hem=-.170, end=.50, body=(), z0=.30, sw=.0088, st=.0070, band=.036, button='#5a3a22'):
    """Hand-knitted cardigan: small plain stitches in straight columns, ribs at hem and cuffs, a ribbed band with buttons along the front."""
    c0, bt = lin(color), lin(button); B = np.array(body); fr, bk, sd = (float(np.interp(z0, B[:, 0], B[:, q])) for q in (1, 2, 3)); ra = (fr + bk + 2 * sd) / 4
    def f(Q, X, N):
        q = W.Cut(Q, hz, k); P = q.P; e = Q['edge'] / k; sl = q.sl & (Q['s'] > .125); ya = np.minimum(np.abs(q.y), .90 * sd); xo = np.sqrt(1 - (ya / (sd * 1.04)) ** 2) * np.where(q.x > -.01, fr, -bk); up = step(z0 - .03, z0 + .05, q.z); a1 = np.arctan2(ya * np.sign(q.y), xo); far = (np.abs(q.y) - ya) * 1.25 / ra * np.sign(q.y) * np.where(q.x > -.01, 1, -1); az = q.az + (a1 + far - q.az) * up * (np.abs(a1 - q.az) < 1.6)          # over the shoulders a column stays as far from the middle as below; the seam of the sleeve lies a hand below the shoulder
        d = P - Q['C']; t = np.cross(Q['E1'], Q['E2']) * np.where(P[:, 1:2] > 0, -1, 1); u = np.where(sl, np.arctan2((d * Q['E1']).sum(1), (d * Q['E2']).sum(1)) * Q['R'] / k, az * ra); v = np.where(sl, -(Q['s'] + (d * t).sum(1)) / k, np.where(q.z > z0, z0 + np.hypot(np.maximum(q.z - z0, 0), np.clip(np.abs(xo) - np.abs(q.x), 0, None) * up), q.z))
        i, j = np.round(u / sw), np.round(v / st); x, y = u / sw - i, v / st - j; leg = np.exp(-(((np.abs(x) - .25) + .26 * y) / .15) ** 2); h = leg * (1 - .30 * np.abs(2 * y)); one = (np.sin(i * 12.99 + j * 78.23 + 40 * sl) * 43758.5) % 1                                            # each stitch is two legs that meet below, one column beside the other
        low, cuff, edge = (q.z < hem + .062) & ~sl, sl & (q.s / k > end - .062), (e < band) & ~sl; rib = low | cuff | edge; r = .5 + .5 * np.cos(np.where(edge, (e - .004) / .0098, u / .0112) * 2 * math.pi); h = np.where(rib, r, h)
        c = c0 * np.where(rib, .61 + .34 * h, .63 + .43 * h)[:, None] * (.95 + .10 * one)[:, None]; hem_ = np.maximum(W.line(e, band, .0022) * ~sl, np.maximum(W.line(q.z, hem + .062, .0022) * ~sl, W.line(q.s / k, end - .062, .0022) * sl)); c = c * (1 - .28 * hem_)[:, None]
        zb = ((q.z + .014) % .086) - .043; on = q.front & (q.z < .27) & (q.z > hem + .02); w = np.hypot(e - .018, zb); knob = on & (q.y > 0) & (w < .0098); hole = on & (q.y < 0) & (np.abs(zb) < .0014) & (np.abs(e - .018) < .0075); c = np.where(knob[:, None], bt * (1.15 - .55 * step(.0066, .0080, w) + .5 * step(.0086, .0098, w))[:, None] * np.where(np.hypot(np.abs(e - .018) - .0022, zb) < .0014, .3, 1)[:, None], c); c = c * (1 - .7 * hole)[:, None]
        rr = np.where(rib, .0012, .0009) * h - .0008 * hem_ + .0012 * edge; return W.finish(q, c, np.where(knob, .0034, rr), .93, .13)
    return f
for _n, _f in (('cardigan', cardigan), ('wool', wool), ('checked', checked), ('pullunder', pullunder)): setattr(W, _n, _f)


class Dressed(Figure3):
    """A person whose sleeves are cut into the shoulder: bones of their own let the cloth follow a raised arm."""
    def more_bones(s, r):
        for S in 'LR': r.bone('slip' + S, 'foot' + S, s.J['foot' + S] + s.fig.G['foot' + S] @ V(.10, 0, 0) * s.k - V(0, 0, s.fig.ank))
        for S in 'LR': [r.bone(n + S, 'clav' + S, s.J['upperArm' + S]) for n in ('shol', 'arm', 'turn')]             # half the swing of the arm, the whole swing, and half of its turn about itself (folk.js)

    def body_w(s, p):
        """The clothes that lie on each other share one law, so that they never rub through: the body as far as the armhole, there a little of the arm's swing, and the whole of it a hand further out.
        The turn of the arm about itself comes in along the sleeve and not at the shoulder, where it wrung the cloth to a thread."""
        if p.kind != 'top': return Figure3.body_w(s, p)
        r, P, k, J0 = s.rig, p.V, s.k, s.fig.J0; i = r.ix; n = len(P); h = armhole(s.fig, P) / k; d = (J0['upperArmL'][2] - P[:, 2]) / k; y = np.abs(P[:, 1]) / k; B = spine_w(P[:, 2], J0, np.zeros((n, len(BONES)))); O = r.zero(n); on = np.asarray(p.on); sa = np.asarray(p.s); ua = s.fig.l['ua']
        for b in ('hips', 'spine1', 'spine2', 'chest'): O[:, i[b]] = B[:, K.BI[b]]
        nk = step(s.hz + .50 * k, s.hz + .57 * k, P[:, 2]) * (1 - on); O[:, i['neck']] = O[:, i['chest']] * nk; O[:, i['chest']] *= 1 - nk
        cl = .75 * step(.05, .13, y) * step(.16, .04, d); sh = step(-.060, .035, h) * (1 - .80 * step(.02, .13, d)); far = np.maximum(step(.0, .095, h), on * step(.05, .13, sa / k)); x = sa / ua; e = step(ua - .055, ua + .055, sa) * on; t2 = np.clip((x - .52) / .34, 0, 1); t0 = np.clip((.52 - x) / .34, 0, 1); t1 = 1 - t0 - t2
        for S, m in (('L', 1), ('R', -1)):
            q = P[:, 1] * m > 0; c = np.where(q, cl, 0)[:, None]; g = O * c; O -= g; O[:, i['clav' + S]] += g.sum(1); c = np.where(q, sh, 0)[:, None]; g = O * c; O -= g; O[:, i['shol' + S]] += g.sum(1); c = np.where(q, far, 0)[:, None]; g = O * c; O -= g; a = g.sum(1)
            O[:, i['arm' + S]] += a * (1 - e) * t0; O[:, i['turn' + S]] += a * (1 - e) * t1; O[:, i['upperArm' + S]] += a * (1 - e) * t2; O[:, i['foreArm' + S]] += a * e
        return O / np.maximum(O.sum(1, keepdims=True), 1e-9)


class Dayi(Dressed):
    HEAD = Old; SHOE, PAINT = staticmethod(shoe_solid), staticmethod(shoe_colour)
    def more_bones(s, r):
        Dressed.more_bones(s, r)
        r.bone('cloth', 'hips', V(-.16, -.105, s.hz)); r.bone('cloth2', 'cloth', V(-.19, -.105, s.hz - .10)); r.bone('stool', None, V(0, 1.0, 0)); r.bone('glass', None, V(0, -1.0, .8))

    def under(s, name, p):
        if name == 'vest': h = s.HEM; p.calm = lambda Q: step(h + .080, h + .058, (Q['P'][:, 2] - s.hz) / s.k)                    # the ribbed hem
        if name == 'top': h = armhole(s.fig, p.Q['P']); return .0165 * step(.012, -.010, h) * step(s.hz + .57 * s.k, s.hz + .53 * s.k, p.Q['P'][:, 2])
        if name == 'leg': return np.maximum(.060 * step(.150, .175, p.Q[:, 2]), .018 * step(.09, .06, p.Q[:, 2]))      # in the trousers, and in the shoe (the hollow of its sole is thin)
        if name == 'collar': q = p.Q['P']; return .014 * step(.045, .010, q[:, 0] / s.k) * step(s.hz + .545 * s.k, s.hz + .525 * s.k, q[:, 2])      # its back lies in the vest
        return Figure3.under(s, name, p)

    def extra_collar(s, p, *a):
        """Collar with its stand buttoned: behind the slit between the two tips lies a strip of the shirt with its button."""
        Figure3.extra_collar(s, p, *a); k = s.k; r, z, up = a[5], a[7], a[2]; n, m = 13, 7; t = np.linspace(-.42, .42, n); zz = np.linspace(-.060, up * .92, m); G_ = np.array([[(math.cos(b) * (r - .0035 - .10 * max(0, -c)) * 1.04 + .30 * c - .006, math.sin(b) * (r - .0035), z + c - .0168 * math.cos(b)) for b in t] for c in zz]).reshape(-1, 3) * k + V(0, 0, s.hz); I = np.arange(n * m).reshape(m, n); q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4); T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); X = s._carry(G_, .5); N = vnormals(X, T); T = T if N[:, 0].mean() > 0 else T[:, ::-1]; X, T, G_ = C.subdivide(X, T, G_); f0 = checked(s.hz, k); b0 = z + .012 - .0168
        def col(Q, X, N): c, h, ro = f0(dict(P=Q, s=np.zeros(len(Q)), on=np.zeros(len(Q))), X, N); c = np.array(c); d = np.hypot(Q[:, 1], Q[:, 2] - s.hz - b0 * k); c[d < .0062] = lin('#efe9dc'); c[(d > .0062) & (d < .0074)] *= .45; e = np.abs(np.abs(Q[:, 1]) - .013) < .0007; c[e] *= .7; return c, h, ro
        s.add('placket', X, T, G_, col, 60, keep=np.full(len(X), .7), W=s.weights('collar', type('P', (), dict(V=X, Q=dict(P=G_))))) 

    def extra_roll(s, p):
        """The rolled-up sleeve: a thick turned band around the forearm."""
        A = p.X; e = p.s[p.on > .5].max(); f0 = checked(s.hz, s.k)
        for S, m in (('L', 1), ('R', -1)):
            k = (p.on > .5) & (p.V[:, 1] * m > 0) & (p.s > e - .03); c = A[k].mean(0); a, b = s.J['foreArm' + S], s.J['hand' + S]; u = nrm(b - a); R = np.linalg.norm((A[k] - c) - ((A[k] - c) @ u)[:, None] * u, axis=1).mean(); t0 = nrm(np.cross(u, V(0, 0, 1))); B = np.stack([u, t0, np.cross(u, t0)], 1)
            def f(P): q = (P - c.astype(F32)) @ B.astype(F32); an = np.arctan2(q[:, 2], q[:, 1]); r = np.hypot(q[:, 1], q[:, 2]) - R - .002 - .003 * np.sin(an * 3 + 1) - .002 * np.sin(an * 7); d = np.hypot(np.maximum(np.abs(q[:, 0] + .012) - .022, 0), r) - .0085; return d + .0022 * bump(q[:, 0] + .012 + .004 * np.sin(an * 2), 0, .003) * (r > 0)
            X, T = mesh(f, c - .11, c + .11, .005); q = (X - c) @ B; Q = np.column_stack([q, np.arctan2(q[:, 2], q[:, 1]) * R]); g = lambda Q, X, N: f0(dict(P=np.column_stack([Q[:, 3] / 1.35 * 0 + Q[:, 3] / 1.35, 0 * Q[:, 0], 0 * Q[:, 0] + s.hz]), s=Q[:, 0] + .31 * s.k, on=np.ones(len(Q))), X, N); W_ = s.rig.zero(len(X)); W_[:, s.rig.ix['foreArm' + S]] = 1; s.add('roll', X, T, Q, g, 170, W=W_, dens=.9)

    def thing_cloth(s):
        """Checked handkerchief hanging out of the back pocket."""
        t = next(p for p in s.parts if p.name == 'trousers'); y0, hz, k = -.106 * s.k, s.hz, s.k; q = t.V[(np.abs(t.V[:, 1] - y0) < .02)]; surf = lambda z: q[np.abs(q[:, 2] - z) < .02][:, 0].min(); z0 = hz - .100 * k; x = [surf(z0) + .010, surf(z0 + .008) - .006, surf(z0 - .02) - .012, surf(z0 - .045) - .010, surf(z0 - .07) - .008]; z = [z0 - .02, z0 + .010, z0 - .018, z0 - .045, z0 - .076]; sw = Sweep([(a, y0 + .003 * i, b) for i, (a, b) in enumerate(zip(x, z))], V(-1, 0, 0), [(.005, .005, .022, .022, 2.4), (.0055, .0055, .026, .026, 2.4), (.005, .005, .031, .028, 2.4), (.005, .005, .034, .028, 2.6), (.003, .003, .016, .030, 2.6)], 40)
        def f(P): yy = (P[:, 1] - y0) / .05; return sw(P + np.stack([.007 * np.sin(yy * 5 + 1) * step(z0 + .01, z0 - .08, P[:, 2]), 0 * yy, 0 * yy], 1).astype(F32))
        A, T = mesh(f, V(min(x) - .05, y0 - .09, z0 - .18), V(max(x) + .05, y0 + .09, z0 + .05), .0042); a, b = lin('#b0302c'), lin('#f2e8d6')
        def col(Q, X, N): P = AR(Q); u, v = P[:, 1] - y0, P[:, 2]; c = np.tile(a, (len(P), 1)); o = np.floor(v / .015) % 2 * .0075; c = mixc(c, b, 1. * (np.hypot((u + o) % .015 - .0075, v % .015 - .0075) < .0037)); g = fbm(P, 80, 2, .5, 3); return c * (.85 + .3 * g)[:, None], g * .0004, np.full(len(P), .9, F32)
        w = s.rig.zero(len(A)); i = s.rig.ix; d = step(z0 + .010, z0 - .03, A[:, 2]); e = step(z0 - .03, z0 - .07, A[:, 2]); w[:, i['hips']] = 1 - d; w[:, i['cloth']] = d * (1 - e); w[:, i['cloth2']] = d * e; s.add('hank', A, T, A, col, 90, W=w, dens=1.0); s.rig.at['cloth'] = V(x[2], y0, z[2] + .02); s.rig.at['cloth2'] = V(x[3], y0, z[3])

    def thing_stool(s):
        """Low wooden stool with a seat of woven straw."""
        h, a = .40, .165; legs = [(sx, sy) for sx in (-1, 1) for sy in (-1, 1)]
        def f(P):
            d = box(P, (0, 0, h - .012), (a, a, .017), .014) + .0012 * np.sin(np.minimum(a - np.abs(P[:, 0]), a - np.abs(P[:, 1])) * 420) * (P[:, 2] > h - .02); d = smax(d, -(ellipsoid(P, (0, 0, h + .013), (.15, .15, .016))), .006)
            for x, y in legs: d = np.minimum(d, capsule(P, (x * .135, y * .135, h + .004), (x * .165, y * .165, .014), .0165, .0140))
            for q, z in ((.150, .15), (.146, .25)):
                for x in (-1, 1): d = np.minimum(d, capsule(P, (x * q, -q, z), (x * q, q, z), .0085)); d = np.minimum(d, capsule(P, (-q, x * q, z - .03), (q, x * q, z - .03), .0085))
            return smax(d, -P[:, 2], .002)
        W0, St = lin('#8a5a34'), lin('#d3ab62')
        def col(Q, X, N): P = AR(Q); g = fbm(P * [1, 1, .15], 60, 3, .6, 4); c = np.tile(W0, (len(P), 1)) * (.65 + .7 * g)[:, None]; seat = (P[:, 2] > h - .032) & (np.maximum(np.abs(P[:, 0]), np.abs(P[:, 1])) < .1655) & (np.hypot(np.abs(P[:, 0]) - .135, np.abs(P[:, 1]) - .135) > .019); e = np.minimum(a - np.abs(P[:, 0]), a - np.abs(P[:, 1])); r = .5 + .5 * np.sin(e * 420); dia = np.abs(np.abs(P[:, 0]) - np.abs(P[:, 1])) < .003; cs = St * (.45 + .6 * r)[:, None] * (.8 + .4 * g)[:, None]; cs = np.where(dia[:, None], cs * .5, cs); return np.clip(np.where(seat[:, None], cs, c), .004, .8), np.where(seat, .0010 * r, g * .0006), np.where(seat, .85, .6).astype(F32)
        s.solid3('stool', f, V(-.21, -.21, -.01), V(.21, .21, .45), col, 460, 'stool', .0062, (0, 1.0, 0), .42)

    def thing_glass(s):
        """Tulip glass of tea on its saucer, with a little spoon."""
        k = 1.22; prof = np.array([(0, .0215), (.006, .0225), (.022, .0265), (.040, .0215), (.050, .0205), (.066, .0245), (.080, .0285)]) * k; H = .080 * k
        def f(P):
            r = np.hypot(P[:, 0], P[:, 1]); z = P[:, 2] - .010; g = np.maximum(r - np.interp(z, prof[:, 0], prof[:, 1]), np.abs(z - H / 2) - H / 2); g = smax(g, -np.maximum(r - np.interp(z, prof[:, 0], prof[:, 1]) + .0028, H - .013 - z), .002); sa = np.maximum(np.abs(P[:, 2] - .004 - .010 * np.clip((r - .030) / .032, 0, 1) ** 1.6) - .0032, r - .064); return np.minimum(np.minimum(g, sa), capsule(P, (.034, -.030, .0125), (.030, .052, .021), .0040, .0026))
        tea, rim, white, red, steel = (lin(q) for q in ('#9c2f0e', '#f0ded0', '#f3efe6', '#b5322c', '#d8d8d4'))
        def col(Q, X, N): P = AR(Q); r = np.hypot(P[:, 0], P[:, 1]); z = P[:, 2] - .010; gl = (r < np.interp(z, prof[:, 0], prof[:, 1]) + .0015) & (z > .0015); full = z < H - .011; az = np.arctan2(P[:, 1], P[:, 0]); hi = np.exp(-((((az + math.pi) % (math.pi / 2)) - .7) / .16) ** 2); c = np.where(full[:, None], mixc(np.tile(tea, (len(P), 1)), np.array((.95, .45, .16)), .55 * hi), rim); sp = ~gl & (np.hypot(P[:, 0] - .032, np.maximum(np.abs(P[:, 1] - .011) - .042, 0)) < .0060) & (P[:, 2] > .0135); s_ = np.where((np.abs(r - .056) < .0035)[:, None], red, white); c = np.where(gl[:, None], c, np.where(sp[:, None], steel, s_)); return np.clip(c, .004, .88), 0 * z, np.where(gl, .16, .3).astype(F32)
        s.solid3('glass', f, V(-.075, -.075, -.004), V(.075, .075, .125), col, 330, 'glass', .0030, (0, -1.0, .8), 1.0)


def detail(own, P, N):
    """Texel density by place: the game sees the folk from behind and above, so back, shoulders and head get more, inner legs and undersides less."""
    back = np.clip(-N[:, 0], 0, 1); up = np.clip(N[:, 2], 0, 1); return .86 + .22 * back + .18 * up - .14 * np.clip(-N[:, 2], 0, 1)


def below_arm(own, P, N):
    """The shirt below the arm is stretched most when the fist goes up: more picture there."""
    y = np.abs(P[:, 1]); return np.where(own == 1, 1 + .8 * step(.15, .19, y) * step(.40, .34, y) * step(.25, -.15, N[:, 2]), 1.)


# ---------------------------------------------------------------------------------------------------- Teyze
class Aunt(Head):
    """Teyze: round cheeks, warm eyes a little larger than life, the scarf tied under the chin, a strip of grey hair above the forehead."""
    def rim(h, P): return (np.abs(P[:, 1] / .0700) ** 2.3 + np.abs((P[:, 2] - .1010) / .0905) ** 2.3) ** (1 / 2.3) * .07 - .07
    def hatf(h, P):
        z, x, y = P[:, 2], P[:, 0], np.abs(P[:, 1]); az = np.arctan2(P[:, 1], x); sk = h.skull(P); fc = smin(smin(sk, ellipsoid(P, (.004, 0, .112), (.094, .091, .118)), .02), capsule(P, (.045, 0, .034), (.066, 0, .020), .040, .028), .03)
        neck = Sweep([(.000, 0, .06), (-.010, 0, .00), (-.022, 0, -.055), (-.036, 0, -.105), (-.052, 0, -.190)], V(1, 0, 0), [(.070, .078, .076, .076, 2.1), (.074, .084, .088, .088, 2.1), (.080, .104, .122, .122, 2.2), (.080, .122, .140, .140, 2.2), (.070, .126, .110, .110, 2.0)], 30)(P)
        fold = np.sin(np.arctan2(z - .02, y + .02) * 16) * step(.12, .02, z) * .0022 + np.sin(az * 7 + 1.2 * np.sin(z * 24 + 1)) * .0050 * step(.03, -.06, z) + (fbm(np.asarray(P, F32), 22, 2, .5, 7) - .5) * .007; d = smin(fc - .0095 - .005 * step(.15, .22, z) * step(.08, -.04, x), neck, .030) + fold
        low = np.interp(x, [-.13, -.04, .02, .060], [-.225, -.150, -.070, -.022]) + .55 * y * step(.0, -.05, x); d = smax(d, low - z, .006); d = smax(d, -np.maximum(h.rim(P), .020 - x), .006)                 # behind it falls to a point, in front it ends at the knot
        kn = ellipsoid(P, (.092, .002, -.016), (.023, .027, .020)); f = .004 * np.sin(P[:, 1] * 260 + z * 40); t1 = Sweep([(.094, .008, -.020), (.112, .028, -.050), (.114, .046, -.092), (.108, .058, -.128)], V(1, 0, 0), [(.012, .010, .014, .014, 2), (.008, .008, .026, .026, 2), (.006, .006, .031, .031, 2), (.003, .003, .006, .006, 2)], 20)(P) - f * .5; t2 = Sweep([(.094, -.004, -.020), (.112, -.022, -.046), (.113, -.038, -.080), (.108, -.050, -.108)], V(1, 0, 0), [(.012, .010, .014, .014, 2), (.008, .008, .024, .024, 2), (.006, .006, .028, .028, 2), (.003, .003, .006, .006, 2)], 20)(P) + f * .5; return np.minimum(d, smin(kn, np.minimum(t1, t2), .007))
    def almond(h, P): c = AR((0, .0325, .1205)); q = h.fold(P); return Head.almond(h, (q - c) / 1.22 + c) * 1.22
    def _moust(h, P, d): L = h.fold(P); d = smin(d, ellipsoid(L, (.076, .000, .010), (.030, .030, .018)), .02); return smin(d, ellipsoid(L, (.0620, .0430, .0640), (.0260, .0200, .0240)), .018)
    def hat_colour(h, P):
        P = AR(P); a, *pal = (lin(q) for q in h.f.hatc); az = np.arctan2(P[:, 1], P[:, 0]); n = fbm(P, 40, 3, .6, 2); u = np.stack([az * .088, P[:, 2] + .5], 1).astype(F32); f1, _, r, c1 = cells(u, .046, .70, 11); f2, _, r2, _ = cells(u + .011, .021, .8, 12); c = np.tile(a, (len(P), 1)) * (.88 + .22 * n)[:, None]; pal = np.array(pal); q = pal[(r * len(pal) * .999).astype(int)]; an = np.arctan2(u[:, 1] - c1[:, 1], u[:, 0] - c1[:, 0])
        c = mixc(c, lin('#4f7f4c'), 1. * (f1 < .0175) * (np.cos(3 * an + r * 6) > .80)); pet = .0112 + .0026 * np.cos(5 * an + r * 9); c = np.where((f1 < pet)[:, None], q, c); c = np.where(((f1 < .0066) & (f1 > .0050))[:, None], q * .5, c); c = np.where((f1 < .0040)[:, None], lin('#e7c14c'), c); c = np.where(((f2 < .0036) & (f1 > .0185))[:, None], pal[(r2 * len(pal) * .999).astype(int)], c); o = h.rim(P); f = P[:, 0] > .012; t = np.arctan2(P[:, 2] - .101, P[:, 1]); b = (o < .0085) & f; c = np.where(b[:, None], lin(h.f.hatc[1]) * (.85 + .3 * n)[:, None], c); be = np.hypot(((t * 15 / math.pi) % 1 - .5) * .0147, o - .0122) < .0034; c = np.where((be & f)[:, None], np.where((np.floor(t * 15 / math.pi) % 2 < 1)[:, None], lin('#2f8f8a'), lin('#e2a83a')), c); return np.clip(c, .003, .85), n * .0008 + .0012 * (be & f), np.full(len(P), .85, F32)
    def skin_colour(h, P, N=None):
        c, r, ro, em = Head.skin_colour(h, P, N); P = AR(P); y, z = np.abs(P[:, 1]), P[:, 2]; b = np.exp(-((y - .046) / .017) ** 2 - ((z - .076) / .015) ** 2) * (P[:, 0] > .02); c, ro = lively(h, P, mixc(c, c * AR((1.12, .66, .62)), .75 * b), ro, em, '#5d3a20', 1.15, .85)
        s = fbm(np.stack([y * 90, z * 14 - y * 30, 0 * y], 1).astype(F32), 1.0, 2, .5, 4); g = step(.1715, .1745, z - .10 * y + .004 * s) * (P[:, 0] > 0); part = np.exp(-(P[:, 1] / .0020) ** 2); return mixc(c, (lin('#5a5049') + (lin('#c4bcb0') - lin('#5a5049')) * step(.35, .70, s)[:, None]) * (1 - .45 * part)[:, None], g), r + .0012 * g * s, np.where(g > .5, .6, ro).astype(F32), 0 * em


def shalvar(hz, k, color='#27365f', petals='#e58aa0', heart='#f3d27a', leaf='#6f9a6a'):
    """Printed cotton for wide baggy trousers: roses, small blossoms and leaves on a dark ground."""
    A, B, Cc, D = (lin(q) for q in (color, petals, heart, leaf))
    def f(Q, X, N):
        q = W.Cut(Q, hz, k); lg = step(-.02, -.10, q.z); u = np.where(lg > .5, np.arctan2(np.abs(q.y) - .10, q.x + .004) * .125 + .4 * np.sign(q.y), q.az * .19); P = np.stack([u, q.z, 0 * u], 1).astype(F32); g = fbm(q.P, 90, 2, .5, 3); big = fbm(q.P, 9, 3, .55, 5); c = np.tile(A, (q.n, 1)); w = P + AR([[.5, .5, 0]]) + (.010 * (fbm(P, 70, 2, .5, 8) - .5))[:, None] * AR([[1, 1, 0]])
        f3, _, _, _ = cells((w + AR([[.3, .1, 0]]))[:, :2], .040, .8, 9); f1, _, _, cc = cells(w[:, :2], .088, .70, 5); c = mixc(c, D, 1. * (f1 < .034) * (f1 > .021) * (big > .46)); c = mixc(c, B * .85, 1. * (f3 < .0068) * (f1 > .036)); c = mixc(c, Cc, 1. * (f3 < .0026) * (f1 > .036)); pet = .0185 + .0045 * np.cos(5 * np.arctan2(w[:, 1] - cc[:, 1], w[:, 0] - cc[:, 0])); c = mixc(c, B, 1. * (f1 < pet)); c = mixc(c, B * .62, 1. * (f1 < .0125) * (f1 > .0095)); c = mixc(c, Cc, 1. * (f1 < .0062)); return W.finish(q, c, 0, .82, .16)
    return f
setattr(W, 'shalvar', shalvar)
TEYZE = dict(build=Build(height=1.55, **{**CA.WOMAN, 'shoulder': .94, 'waist': 1.36, 'chest': 1.20, 'hip': 1.32, 'neck': 1.05, 'limb': 1.16, 'hand': 1.14, 'bust': 1.20}, fat=1.05, stoop=5), short=(.84, -.060),
             face=Face(woman=1, age=.80, brow=1.7, jaw=1.06, skin='#d2997a', hair='#54443a', style='none', hat='scarf', hatc=('#ddd0b6', '#c8344c', '#2f7f86', '#d9822f'), full=1.9, nose=1.28, open=.40, smile=.42, seed=9, size=1.40), pose=dict(STANCE, armL=easy(), armR=easy()), fingers=dict(L='relax', R='relax'), bare=.16, socks=('#e4d8c2', '#c9a184'), rib=.0004, toes=1, slipper=('#2a9a94', '#17615f', '#8fd0c4'),
             wear=[dict(kind='trousers', cut=dict(ease=.030, leg=((0, .136), (.5, .144), (1, .136), (1.4, .118), (1.66, .068), (2, .056)), cuff=1.74, waist=.13), col=('shalvar', {}), tris=1500, floor=.38, long=1.12, around=1.05, soft=4e-6, pins='waist cuff=900,.03', dens=.95),
                   dict(kind='top', cut=dict(ease=.026, hem_=-.10, cuff=.40, sleeve=((0, .080), (1, .070), (2, .05)), neck=(.512, .28, .080, .076), body=[(-.2, .196, .172, .224), (.1, .204, .158, .212), (.3, .180, .134, .180), (.45, .108, .104, .148)]), col=('shirt', dict(a='#efe4cd', b='#efe4cd', kind='plain', hem=-.08, end=.12)), front=.165, tris=330, long=1.02, around=1.0, bend=3e-6, soft=6e-6, pins='neck', dens=.8, floor=.4),
                   dict(kind='top', cut=dict(ease=.040, hem_=-.170, cuff=1.90, sleeve=((0, .088), (1, .073), (1.6, .061), (1.84, .041), (2, .034)), neck=(.530, .26, .088, .084), body=[(-.2, .206, .186, .238), (0, .222, .178, .230), (.1, .226, .166, .220), (.3, .200, .146, .198), (.45, .130, .122, .166)], open_=lambda z: .009 + .42 * step(.26, .52, z) * (z - .26).clip(0)), col=('cardigan', dict(color='#a03c50', hem=-.170, end=.50, body=[(-.2, .206, .186, .238), (0, .222, .178, .230), (.1, .226, .166, .220), (.3, .200, .146, .198), (.45, .130, .122, .166)])), post=aunt_post, tris=1900, long=1.06, around=1.0, bend=8e-6, soft=1.6e-5, pins='neck=1500,.17 cuff=1300,.06 all=36', dens=1.1)],
             tris=dict(hat=1750, leg=300, slipper=460),
             human=dict(sex='f', age=66, muscle=.35, weight=.80, height=1.55, look=dict(cheek_volume=.65, head_fat=.62, head_round=.45, head_age=.30, nose_scale_horiz=.28, nose_volume=.30, nose_hump=.10, eye_scale=.60, mouth_scale_horiz=.1, mouth_angles_up=.25, neck_double=.42, eye_bag=.30, mouth_laugh_lines_out=.20), mood={'mouth-corner-puller': .40, 'mouth-compression': .25, 'eye-slit': .10, 'eyebrows-up': .15}), faces=dict(shout={'mouth-elevation': .55, 'mouth-upward-retraction': .60}),          # (a smile would part her lips)
             soften=.25, skin=dict(tone='#d8a987', hair='#7a6c60', brows=dict(thick=.85, density=1.1), scalp=1., wrinkles=.50, red=1.35, blotch=.25, spots=.05, lips=1.2, seed=6, shade=.10), iris='#5a3a22', locks='#7a6a5c', head=1.12, hand=1.12, arm=1.16, sleeve=.85,
             bind=dict(fingers=[(8, 12, 7), (9, 12, 7), (11, 14, 8), (14, 17, 10)], spread=(-9, -2, 7, 17), thumb=(-12, -6, 4, 1)), skin_tris=dict(head=3700, arm=1750), wrist=.05)


class Teyze(Dressed):
    HEAD = Aunt; HEM = -.170; INNER = lambda s: s._cut.get('cuff') == .40
    def under(s, name, p):
        """The trousers are drawn 5 cm behind their place as far down as a hand below the hems: no fold of theirs comes through blouse or cardigan, not even with a raised knee."""
        if name == 'trousers': p.near = .05; return .050 * step(s.HEM - .16, s.HEM - .07, (p.Q['P'][:, 2] - s.hz) / s.k)
        if name == 'top' and s.INNER(): p.near = .14                                  # the front edges of the cardigan swing aside with a raised knee
        return Figure3.under(s, name, p)
    def head(s):
        f, lo, hi, col, q = s.hat(); s.hat_f = f; A, T = mesh(f, V(*lo) + s.a.HJ, V(*hi) + s.a.HJ, .0036); T = T[~f.under(A)[T].all(1)]; A, T = big(A, T); i, T = np.unique(T, return_inverse=True); A, T = A[i], T.reshape(-1, 3); Q = q(A); s.add('hat', A, T, Q, col, s.d['tris'].get('hat', 900), dens=s.d.get('hat_dens', 1.25), keep=f.keep(Q)); s.over()
    def head_w(s, name, part):
        if name != 'hat': return Figure3.head_w(s, name, part)
        o = s.fig.J1['head']; q = (part.V - V(o[0], 0, o[2])) / 1.205; z, x = q[:, 2], q[:, 0]; i = s.rig.ix; W_ = s.rig.zero(len(z)); c = step(-.02, -.14, z) * np.where(x > .06, .45, 1.0); W_[:, i['cap']] = 1 - c; W_[:, i['neck']] = c * .35; W_[:, i['chest']] = c * .65; p = [p for p in s.parts if p.name == 'top'][-1]; tr = cKDTree(p.V); k = np.maximum(step(-.065, -.125, z) * step(.04, .0, x), step(.050, .020, tr.query(part.V)[0]) * step(-.005, -.045, z) * step(.075, .045, x)); return W_ * (1 - k)[:, None] + near_w(tr, p.W, part.V) * k[:, None]                # the point behind lies on the back
    def over(s):
        """The point of the scarf lies on the cardigan: what is below it is drawn 3 cm behind its place and never comes through."""
        for p in s.parts:
            if p.name == 'top': k = .030 * step(.008, .001, np.asarray(s.hat_f(p.V))) * step(.10, .07, p.V[:, 0] - s.fig.J1['chest'][0]); p.deep = k if p.deep is None else p.deep + k


# ---------------------------------------------------------------------------------------------------- what they wear on their heads (metres of the person, origin where skull and spine meet)
def kasket(a):
    """Flat cap of eight wool pieces: a band round the head, a soft crown that hangs over it and is pulled forward onto a short peak."""
    dist = a.fine_head()[3]; R = rot_axis(V(0, 1, 0), math.radians(5)); R2 = rot_axis(V(0, 1, 0), math.radians(17))
    def f(P):
        q = AR(a.local(P)); x, y, z = q[:, 0], q[:, 1], q[:, 2]; sk = dist(P) / a.g; az = np.arctan2(y, x + .004); r = np.hypot(x, y); base = .058 + .24 * x
        d = ellipsoid(q, (-.012, 0, .128), (.120, .104, .043), R); d = smin(d, ellipsoid(q, (.044, 0, .118), (.078, .084, .033), R), .028); d = smin(d, ellipsoid(q, (-.004, 0, .120), (.100, .088, .052)), .02); band = smax(sk - .0105, np.maximum(base - z, z - .128), .005); d = smin(d, band, .024); d = smax(d, base - z, .004)
        d = d + .0013 * bump(np.abs(np.sin(az * 4)), 0, .10) * step(.02, .05, r) * step(.128, .142, z) + .0034 * np.sin(az * 7 + 1.0) * step(.06, .10, r) * step(.150, .118, z) + .0026 * np.sin(az * 3 + 2) * step(.05, .10, r) + (fbm(q, 24, 2, .5, 7) - .5) * .0022
        d = np.minimum(d, ellipsoid(q, (-.008, 0, .1715), (.0080, .0080, .0045))); b = ellipsoid(q, (.100, 0, .0865), (.060, .079, .0062), R2); b = smax(b, -(sk - .001), .003); return smin(d, b, .020)
    return f, V(-.17, -.15, -.02) * a.g, V(.20, .15, .20) * a.g, tweed(), a.local


def tweed(a='#6f6456', b='#3b3631', c_='#a08c66', d_='#7d3f2c'):
    """Wool with herringbone, a thin window check in two colours, seams of the eight pieces."""
    A, B, Cc, D = lin(a), lin(b), lin(c_), lin(d_)
    def f(Q, X, N):
        P = AR(Q); u, v = P[:, 1], P[:, 0] + .45 * P[:, 2]; w = .0115; zig = np.abs(((u / w) % 2) - 1) * w; s = .5 + .5 * np.sin((v + zig) * 2 * math.pi / .0042); n = fbm(P, 95, 3, .6, 2); big = fbm(P, 16, 2, .5, 6); c = B + (A - B) * (.62 + .30 * s)[:, None]; ln = lambda t, p, h: np.exp(-((((t + p / 2) % p) - p / 2) / h) ** 2); c = mixc(c, Cc, .65 * np.maximum(ln(u, .046, .0011), ln(v, .046, .0011)) * (.5 + .5 * s)); c = mixc(c, D, .55 * np.maximum(ln(u + .023, .046, .0008), ln(v + .023, .046, .0008)) * (.5 + .5 * s))
        az = np.arctan2(P[:, 1], P[:, 0] + .008); r = np.hypot(P[:, 0] + .008, P[:, 1]); top = P[:, 2] > .125; seam = np.exp(-(np.abs(np.sin(az * 4)) * r / 4 / .0011) ** 2) * top * step(.008, .014, r); c = c * (1 - .55 * seam)[:, None] * (.74 + .44 * n + .16 * big)[:, None]; return np.clip(c, .004, .8), n * .0005 + s * .00010 - .0011 * seam, np.full(len(P), .93, F32)
    return f


def big(A, T, least=.04):
    """Without the crumbs: only pieces that have at least this share of all triangles."""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components; _, c = connected_components(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (len(A),) * 2), False); n = np.bincount(c[T[:, 0]]); return A, T[n[c[T[:, 0]]] >= least * len(T)]


def lying(part, soft=.013, k=36, crest=.004, extra=None):
    """Height of points over the outer side of a garment, its small folds bridged: what a second cloth lies on. → function(points)"""
    V_, T = np.asarray(part.V, float), part.T; N = vnormals(V_, T); m = np.ones(len(V_), bool)
    if isinstance(part.Q, dict): m = (np.asarray(part.Q['rim']) < .01) & (np.asarray(part.Q['on']) < .75)
    X, N = V_[m], N[m]; X, N = (X, N) if extra is None else (np.concatenate([X, extra[0]]), np.concatenate([N, extra[1]])); tr = cKDTree(X)
    def f(P):
        P = np.asarray(P, float); d, i = tr.query(P, k=k); w = np.exp(-(d ** 2 - d[:, :1] ** 2) / (2 * soft ** 2)); n = nrm((w[..., None] * N[i]).sum(1) / w.sum(1, keepdims=True)); x = (w[..., None] * X[i]).sum(1) / w.sum(1, keepdims=True); e = ((X[i] - x[:, None]) * n[:, None]).sum(2); c = w * np.exp(np.clip((e - e.max(1, keepdims=True)) / crest, -30, 0)); return ((P - x) * n).sum(1) - (c * e).sum(1) / c.sum(1), d[:, 0]
    return f


def tent(part, mid, r, z1, rows=9):
    """Between the neck and the neckline of the garment there is a ditch; a scarf goes over it like a tent. → points and normals of that tent: from a ring of radius r at the height z1 straight to the neckline at the sides and behind."""
    P, on = np.asarray(part.V, float), np.asarray(part.Q['on']); e = np.unique(C.rim(part.T)); q = P[e]; e = e[(on[e] < .5) & (q[:, 2] > z1 - .11) & (np.hypot(q[:, 0] - mid[0], q[:, 1]) < .19)]
    if not len(e): return np.zeros((0, 3)), np.zeros((0, 3))
    A_ = P[e]; az = np.arctan2(A_[:, 1], -(A_[:, 0] - mid[0])); X, N = [], []
    for a in np.linspace(-1.95, 1.95, 90):
        w = np.exp(-(np.angle(np.exp(1j * (az - a))) / .07) ** 2)
        if w.sum() < .5: continue
        E = (A_ * w[:, None]).sum(0) / w.sum(); u = V(-math.cos(a), math.sin(a), 0); R = (E - mid) @ u; B = mid * [1, 1, 0] + u * r + V(0, 0, z1)
        if R < r + .004: continue
        E = mid * [1, 1, 0] + u * R + V(0, 0, E[2]); t = E - B; n = nrm(u * -t[2] + V(0, 0, t @ u)); X += [B + t * f for f in np.linspace(.0, .94, rows)]; N += [n] * rows
    return np.array(X).reshape(-1, 3), np.array(N).reshape(-1, 3)


def yemeni(a, below=None):
    """Printed cotton scarf: close round the head, crossed and knotted under the chin, two ends in front. Behind it falls from the neck over the shoulders and lies as a flat, soft point on
    the garment `below`. A strip of hair shows above the forehead."""
    dist = a.fine_head()[3]; body = a.fig.J1['head']; kk = 1.205 / a.g; old = lambda P: (np.asarray(P, float) - V(body[0], 0, body[2])) / 1.205; neck_ = tent(below, V(body[0] - .020 * 1.205, 0, body[2]), .080 * 1.205, body[2] - .046 * 1.205); on = lying(below, extra=neck_); bare = lying(below, .006, 16, .03, extra=neck_); SL, AP, T0 = 1.26, -.262, .0060
    def front(o): return np.interp(o[:, 0], [-.12, -.04, .02, .060], [-.40, -.150, -.070, -.030])
    def vee(o): return AP + SL * (np.sqrt(o[:, 1] ** 2 + .022 ** 2) - .022) - .25 * step(.0, .05, o[:, 0])      # two straight sides that meet in a round point
    def slant(o): return (.120 - 1.6 * (np.abs(o[:, 1]) - .050).clip(0) - o[:, 0]) * .53 + .20 * step(-.060, -.030, o[:, 2])     # the front edges run slantwise from the shoulders to the knot
    def low(o): a, b = (.116 - np.abs(o[:, 1])) * .95, (o[:, 2] - vee(o)) * .74; h = np.clip(.5 + .5 * (a - b) / .030, 0, 1); return a * (1 - h) + b * h - .030 * h * (1 - h)      # corners rounded off before the joints of the arms
    def over(o): return np.minimum(np.minimum(o[:, 2] - front(o), slant(o)), low(o))
    def edge(q): o = old(a.out(q)); return over(o) * kk, o[:, 1] * (1 + .36 * step(.02, -.04, o[:, 0]))       # distance from the lower edge, place along it
    def rim(q): return (np.abs(q[:, 1] / .0665) ** 2.4 + np.abs((q[:, 2] - .0185) / .0945) ** 2.4) ** (1 / 2.4) * .064 - .064
    def lay(P, o):
        """The part that lies on the shoulders and the back: a thin cloth with long soft folds from the neck to the point."""
        g = np.full(len(P), .5, float); i = np.nonzero((o[:, 2] < .02) & (over(o) > -.03) & (o[:, 0] < .10))[0]
        if len(i): h, far = on(np.asarray(P)[i]); e = step(.002, .034, over(o[i])); h = h * e + bare(np.asarray(P)[i])[0] * (1 - e); u = np.arctan2(o[i, 1], .035 - o[i, 2]); s_ = step(.0, -.06, o[i, 2]); fo = (.0030 * np.cos(u * 11 + .8 * np.sin(o[i, 2] * 30)) + .0016 * np.cos(u * 23 + 2)) * s_ * step(-.002, .030, over(o[i])); g[i] = np.maximum(np.maximum((h - T0 * (.42 + .58 * step(.0, .030, over(o[i])))) / 1.205 - fo, -(h + .010) / 1.205), (far - .030) / 1.205)
        return g
    def f(P):
        q = AR(a.local(P)); x, z = q[:, 0], q[:, 2]; y = np.abs(q[:, 1]); az = np.arctan2(q[:, 1], x); sk = dist(P) / a.g; o = AR(old(P)); hull = smin(sk, ellipsoid(q, (.002, 0, .066), (.088, .076, .088)), .030); hull = smin(hull, capsule(q, (.030, 0, -.040), (.052, 0, -.052), .040, .030), .030)
        neck = Sweep([(.000, 0, .06), (-.010, 0, .00), (-.020, 0, -.050), (-.026, 0, -.080), (-.030, 0, -.110)], V(1, 0, 0), [(.058, .070, .066, .066, 2.1), (.066, .076, .078, .078, 2.1), (.076, .082, .100, .100, 2.2), (.076, .080, .108, .108, 2.2), (.066, .060, .096, .096, 2.0)], 30)(o) * kk
        fold = np.sin(np.arctan2(z + .06, q[:, 1] + .02) * 15) * step(.05, -.05, z) * .0020 + np.sin(az * 7 + 1.2 * np.sin(z * 26 + 1)) * .0034 * step(-.03, -.10, z) + (fbm(q, 24, 3, .55, 7) - .5) * .0050; d = smin(hull - .0065 - .004 * step(.09, .15, z) * step(.06, -.04, x), neck, .026) + fold; d = smin(d, AR(lay(P, o) * kk), .018)
        d = smax(d, AR(-over(o) * kk), .003); d = smax(d, -np.maximum(rim(q), .018 - .036 * step(.050, .040, y) * step(.034, .018, z) * step(-.070, -.060, z) - x), .004)      # the wall behind the face; behind the mouth it stands further back, or it is seen between the teeth
        g = np.sin(q[:, 1] * 280 + z * 40) * .0018; kn = ellipsoid(q, (.074, .001, -.094), (.018, .021, .016)) + g; e1 = Sweep([(.076, .006, -.096), (.090, .024, -.122), (.093, .040, -.160), (.088, .050, -.198)], V(1, 0, 0), [(.010, .008, .012, .012, 2), (.006, .006, .024, .024, 2), (.005, .005, .030, .030, 2), (.002, .002, .005, .005, 2)], 20)(q) - g; e2 = Sweep([(.076, -.004, -.096), (.090, -.020, -.118), (.092, -.034, -.150), (.087, -.046, -.178)], V(1, 0, 0), [(.010, .008, .012, .012, 2), (.006, .006, .022, .022, 2), (.005, .005, .027, .027, 2), (.002, .002, .005, .005, 2)], 20)(q) + g; return np.minimum(d, smin(kn, np.minimum(e1, e2), .006))
    f.keep = lambda q: .30 + .70 * np.maximum(np.exp(-(edge(q)[0] / .006) ** 2), np.exp(-(rim(q) / .005) ** 2) * (q[:, 0] > .01))
    f.under = lambda P: (old(P)[:, 2] < -.02) & (old(P)[:, 0] < .03) & (on(P)[0] < -.0015)                    # what lies in the garment below nobody sees
    return f, V(-.27, -.21, -.36) * a.g, V(.16, .21, .19) * a.g, printed(rim, edge), a.local


def printed(rim, edge, ground='#e6dcc6', pal=('#c8344c', '#2f7f86', '#d9822f'), leaf='#4f7f4c', thread='#2f8f8a'):
    """Muslin with roses and small blossoms; the edge is crocheted: little arches with a bead in every second one."""
    G0, L_, T_ = lin(ground), lin(leaf), lin(thread); pal = np.array([lin(p) for p in pal])
    def f(Q, X, N):
        P = AR(Q); az = np.arctan2(P[:, 1], -P[:, 0]); n = fbm(P, 46, 3, .6, 2); fine = fbm(P, 210, 2, .5, 9); w = P + (.006 * (fbm(P, 60, 2, .5, 8) - .5))[:, None]; u = np.stack([az * (.082 + .080 * step(-.05, -.17, P[:, 2]) * (P[:, 0] < .02)), w[:, 2] + .5], 1).astype(F32); f1, _, r, c1 = cells(u, .050, .62, 11); f2, _, r2, c2 = cells(u + .011, .0215, .8, 12); c = np.tile(G0, (len(P), 1)) * (.90 + .20 * n)[:, None]; q = pal[(r * len(pal) * .999).astype(int)]; an = np.arctan2(u[:, 1] - c1[:, 1], u[:, 0] - c1[:, 0])
        leaf_ = (f1 < .0195) & (np.cos(3 * an + r * 6) > .72 + .25 * np.abs((f1 - .0145) / .005) ** 2) & (f1 > .009); c = mixc(c, L_ * (.75 + .5 * fine)[:, None], 1. * leaf_); pet = .0112 + .0022 * np.abs(np.cos(2.5 * an + r * 9)); on = step(pet + .0004, pet - .0004, f1); c = mixc(c, q * (.80 + .45 * step(.0, .011, f1))[:, None], on); ring = np.exp(-((f1 - .0066 - .0008 * np.cos(5 * an + 2)) / .0007) ** 2); c = mixc(c, q * .42, .8 * ring * on); c = mixc(c, lin('#e7c14c'), step(.0036, .0028, f1)); q2 = pal[(r2 * len(pal) * .999).astype(int)]; a2 = np.arctan2(u[:, 1] + .011 - c2[:, 1], u[:, 0] + .011 - c2[:, 0]); s2 = (f2 < .0030 + .0010 * np.cos(5 * a2)) & (f1 > .0205); c = mixc(c, q2, 1. * s2)
        o = rim(P); ra = np.stack([.35 + 0 * P[:, 0], P[:, 1] / .0665, (P[:, 2] - .0185) / .0945], 1); fr = (P[:, 0] > .010) & ((AR(N) * nrm(ra)).sum(1) > -.35); c = c * np.where((P[:, 0] > .010) & ~fr & (o < .012), .72, 1.)[:, None]; t = np.arctan2(P[:, 2] - .0185, P[:, 1]) * .078; k = (t / .0088) % 1 - .5; arch = np.exp(-((np.hypot(k * .0088, (o - .0015) * .9) - .0034) / .0009) ** 2) * (o < .0062); bead = (np.hypot(k * .0088, o - .0062) < .0019) & (np.floor(t / .0088) % 2 < 1); e = fr & (o < .0085) & ((P[:, 2] > -.045) | (P[:, 0] > .048)); c = mixc(c, T_, e * np.clip(arch + .85 * (np.abs(o - .0074) < .0008), 0, 1)); c = mixc(c, lin('#e2a83a'), 1. * (bead & fr)); lo, al = edge(P); lo = lo + .0005; k = (al / .0105) % 1 - .5; ar2 = np.exp(-((np.hypot(k * .0105, (lo - .0010) * .9) - .0040) / .0011) ** 2) * (lo < .0074) * (P[:, 0] < .03); c = mixc(c, T_, np.clip(ar2 + .85 * (np.abs(lo - .0088) < .0010) * (P[:, 0] < .03), 0, 1)); inner = step(-.05, -.35, (AR(N) * nrm(P - AR([.02, 0, -.22]))).sum(1)) * (P[:, 2] < -.050) * (P[:, 0] < .045); c = mixc(c, G0 * .80, 1. * inner); weave = .5 + .25 * np.sin(u[:, 0] * 2 * math.pi / .0016) + .25 * np.sin(u[:, 1] * 2 * math.pi / .0016); return np.clip(c * (.92 + .12 * weave)[:, None], .003, .85), n * .0007 + e * arch * .0009 + .0012 * (bead & fr), np.full(len(P), .80, F32)
    return f


# ---------------------------------------------------------------------------------------------------- skin, eyes, hair: pictures and light meshes
def hair_tile(S, color, seed=0, strands=5, kinds=8):
    """Locks: `kinds` strips side by side from dark to light, root above, point below: colour and relief of single hairs, dark at the root and light at the tip."""
    n = S * 3; y, x = np.mgrid[0:n, 0:n].astype(F32); v, x = (y + .5) / n, (x + .5) / n * kinds; k = np.floor(x).astype(int); x = x - k; rng = np.random.default_rng(seed); H_, B_ = np.zeros((n, n), F32), np.full((n, n), .8, F32)
    for q in range(kinds):
        m = k == q; X, V_ = x[m], v[m]; h, b = np.zeros(len(X), F32), np.full(len(X), .8, F32)
        for j in range(strands): c = (j + .5 + rng.normal(0, .22)) / strands; wob = .05 * np.sin(V_ * rng.uniform(2, 5) + rng.uniform(0, 6)) * rng.uniform(-1, 1); wd = .70 / strands * rng.uniform(.8, 1.4); d = np.clip(1 - ((X - .5 - (c - .5) - wob) / wd) ** 2, 0, None) ** .5 * rng.uniform(.75, 1); on = d > h; b = np.where(on, rng.uniform(.80, 1.14), b); h = np.maximum(h, d)
        H_[m], B_[m] = h, b * (.50 + .66 * q / (kinds - 1))
    fine = fbm(np.stack([(x + k).ravel() * 60, v.ravel() * 5, 0 * v.ravel()], 1).astype(F32), 1.0, 2, .5, seed).reshape(n, n); c = lin(color)[None, None] * (B_ * (.66 + .40 * H_) * (.84 + .30 * fine) * (.40 + .78 * step(0, .62, v)))[..., None]; H_ = H_ + .2 * fine; gx, gy = np.gradient(H_, axis=1) * n / kinds / 46, np.gradient(H_, axis=0) * n / 90; nn = np.stack([-gx, gy, np.ones_like(gx)], 2); bx = lambda a: a.reshape(S, 3, S, 3, -1).mean((1, 3)); nn = bx(nn); nn /= np.linalg.norm(nn, axis=2, keepdims=True); return np.clip(bx(c), 0, .9), nn * .5 + .5


def skin_tiles(a, d, size=2048, say=print):
    """Pictures of head, arm, eyes, mouth and hair for one person."""
    import paint; from folk_atlas import Tile; import human as H; f = size / 2048; S = lambda x: int(round(x * f / 4)) * 4; out = {}; h = a.h; L = paint.lin; sk = dict(d['skin'])
    for name, part, n in (('head', 'head', S(1000)), ('arm', 'forearm_l', S(560))):
        r = paint.raster(part, n); P = a.head_at(r.m.at(a.p)) if name == 'head' else a.arm('L', 2)[1]; q = {k: v for k, v in sk.items() if name == 'head' or k in ('tone', 'seed', 'red', 'hair', 'wrinkles')}; s = paint.skin(h, part, n, **q); c = L(s['color'].reshape(-1, 3)).reshape(n, n, 3)
        if name == 'arm':                                                                       # forearm and hand have one tone: what differs slowly along the arm is shared out
            t = np.asarray(r.image(r.at(a.arm('L', 2)[3][:, None])), float)[..., 0]; on = np.asarray(r.image(np.ones(len(r.P)))) > .5; lum = np.log(np.maximum(c, 1e-4)); mean = lambda m: np.median(lum[m & on], 0); dc = mean((t > 1.02) & (t < 1.25)) - mean((t > .45) & (t < .85)); say('hand against forearm', dc.round(3)); c = c * np.exp((.5 - step(.80, 1.10, t)[..., None]) * dc * .9)
        if name == 'head' and d.get('under'): w = s['mask']('lip_upper')[..., None]; m = under(r, n)[..., None]; c = c * (1 - .72 * m) + lin(d['locks']) * .16 * .72 * m
        out[name] = Tile(c, s['height'] * .001 * a.g, s['rough'], r.image(r.at(H.normals(P, r.m.f))), dark=(.32 if h.sex > .5 else .18) if name == 'head' else .40, red=True, soft=d.get('soften', .40) if name == 'head' else .10, skin=1.0); say(f'painted {name}')
    down = lambda im, n: np.asarray(__import__('PIL.Image', fromlist=['x']).fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).resize((n, n), 1), F32) / 255
    out['eye'] = Tile(L(down(paint.eye(512, iris=d['iris'], age=min(h.age, 40), red=.10, pupil=.42, shade=.55, glint=.95, white='#efe9df'), S(192)).reshape(-1, 3)).reshape(S(192), S(192), 3), dark=.30); out['teeth'] = Tile(teeth_tile(S(256)), dark=.10, open_=.10)
    for k, n in (('mouth', 80), ('tongue', 96), ('sockets', 64)): t = paint.flesh(h, k, S(n)); out[k] = Tile(L(t['color'].reshape(-1, 3)).reshape(S(n), S(n), 3) * np.array(dict(mouth=(.80, .32, .27), tongue=(1.44, 1.02, .91), sockets=(.9, .7, .65))[k], F32) * (tongue_shade(paint.raster(k, S(n))) if k == 'tongue' else 1), dark=dict(mouth=.05, tongue=.2, sockets=.5)[k], red=True, open_=dict(mouth=0., tongue=.05, sockets=.40)[k], deep=dict(mouth=.016, tongue=.004, sockets=.003)[k])
    c, n = hair_tile(S(224), d['locks'], sk['seed']); out['hair'] = Tile(c, flat=n, solid=True); return out


def teeth_tile(S, white='#eadfc9', gum='#a8524c', deep='#260b09', seed=4):
    """Two rows of single teeth (u across, upper row in the upper half, gum at the outer ends): each tooth is round, has its own length and tone and a rounded corner, the gum climbs down
    between them, the mouth is dark between and below them and towards the corners. All of it is colour: inside the mouth the game gives one even light."""
    import paint; n = S * 3; y, x = np.mgrid[0:n, 0:n].astype(F32); x, v = (x + .5) / n, (y + .5) / n; X = np.abs(x - .5); rng = np.random.default_rng(seed); out = np.zeros((n, n, 3), F32); Wh, Gu, De = lin(white), lin(gum), lin(deep)
    for r, m in enumerate((v <= .5, v > .5)):
        w = np.array(paint.TEETH[r]); w = w / w.sum() / 2; ed = np.concatenate([[0], np.cumsum(w)]); a = X[m]; t = np.clip(np.where(r, 1 - v[m], v[m]) / .49, 0, 1.02); i = np.clip(np.searchsorted(ed, a) - 1, 0, 7); f = (a - ed[i]) / w[i]; c = np.abs(2 * f - 1); o = i + 8 * (x[m] > .5); own, tone = rng.uniform(-.014, .010, 16)[o], rng.uniform(.93, 1.04, 16)[o]; g = lambda *q: np.array(q)[i]
        end = (g(1., .955, .985, .950, .940, .93, .92, .92) - g(.050, .070, .085, .080, .075, .05, .05, .05) * c ** g(4.5, 3.6, 1.7, 2.2, 2.4, 4, 4, 4) if r == 0 else g(.975, .985, 1., .965, .95, .94, .93, .93) - g(.04, .04, .10, .08, .08, .05, .05, .05) * c ** g(5, 5, 1.8, 2.2, 2.4, 4, 4, 4)) + own
        g0, gp = (g(.50, .545, .49, .535, .55, .57, .58, .60), .705) if r == 0 else (g(.62, .61, .57, .60, .61, .62, .63, .64), .76); gl = g0 + (gp - g0) * c ** 2.8 + own; bone = step(gl - .012, gl + .014, t) * (1 - step(end - .016, end + .006, t)); pink = 1 - step(gl - .012, gl + .014, t); gap = np.exp(-(np.minimum(f, 1 - f) * w[i] / .0024) ** 2) * (1 - pink)
        neck = step(gl + .16, gl, t); lum = (1 - .36 * c ** 2.6) * (1 - .12 * step(end - .16, end - .01, t)) * (1 - .30 * neck) + .07 * np.exp(-((f - .42) / .17) ** 2 - ((t - .78) / .07) ** 2); col = Wh * (lum * tone)[:, None] * (1 - neck[:, None] * np.array([.02, .08, .20])); gu = Gu * (.62 + .50 * step(g0 - .16, gl, t))[:, None] * (1 - .25 * np.exp(-((t - gl) / .012) ** 2))[:, None]
        q = De * (1 - bone - pink).clip(0, 1)[:, None] + col * bone[:, None] + gu * pink[:, None]; q = q + (De - q) * (.82 * gap)[:, None]; sh = (1 - .955 * step(.12, .34, a)) * (1. if r == 0 else .64); out[m] = q * sh[:, None] ** np.array([.72, 1.12, 1.30])          # shade in a mouth is warm
    return np.clip(out.reshape(S, 3, S, 3, 3).mean((1, 3)), .002, .9).astype(F32)


def tongue_shade(r):
    """Light at the tip, soft shade to the back and down the sides: the tongue looks round."""
    P = r.P; e = np.abs(P[:, 0]) / np.abs(P[:, 0]).max(); b = (P[:, 2].max() - P[:, 2]) / np.ptp(P[:, 2]); return np.asarray(r.image((1 - .72 * step(.10, .62, b)) * (1 - .50 * e ** 3)), F32)[..., None]


def under(r, n):
    """Where the moustache sits: the skin below it is dark with the roots of the hair."""
    P = r.P; x = np.abs(P[:, 0]); y0, y1 = np.interp(x, [0, 10, 20, 30, 36], [677, 677.5, 675, 670, 664]), np.interp(x, [0, 14, 26, 36], [667, 666.5, 663, 659]); return r.image((step(1.5, -1.5, P[:, 1] - y0) * step(-1.5, 1.5, P[:, 1] - y1) * step(37, 31, x) * (P[:, 2] > 95)).astype(F32))


def dayi_hat(s): return kasket(s.a)
def teyze_hat(s): return yemeni(s.a, [p for p in s.parts if p.name == 'top'][-1])
def dayi_locks(s):
    r, a = s.rig, s.a; side = lambda p, n, g: V(-.55, 0, -.95) + g.normal(0, .12, 3); two = lambda p, q, n: np.concatenate([np.linspace(p, q, n), -np.linspace(p, q, n)]); return a.moustache(r) + a.brows(r, 60, 11.0, 1.9, thick=1.25) + sum([a.rim(r, two(p, q, m), y, L, w, sd, way=wy, rise=(0, .5, .9, .7), jit=4.0, pick=(3, 8), n=4) for p, q, m, y, L, w, sd, wy in ((56, 84, 16, 756, 17, 3.4, 21, side), (58, 80, 15, 744, 14, 2.8, 24, side), (106, 178, 32, 740, 25, 3.7, 22, None), (110, 178, 32, 722, 23, 3.4, 25, None), (114, 178, 32, 704, 18, 2.8, 26, None))], [])
def teyze_locks(s):
    r, a = s.rig, s.a; way = lambda p, n, g: V(-.25, np.sign(p[0]) * 1.0, .10 - .012 * abs(p[0])) + g.normal(0, .05, 3); x = np.concatenate([np.linspace(.6, 33, 27), -np.linspace(.6, 33, 27)]); return a.rim(r, np.degrees(np.arctan2(x, 95)), 808 - .012 * np.abs(x) ** 1.8, 34, 3.6, 23, rise=(1.0, 3.0, 3.6, 3.4, 2.5), way=way, jit=1.5)
Dayi.hat, Teyze.hat, Dayi.locks, Teyze.locks = dayi_hat, teyze_hat, dayi_locks, teyze_locks
DAYI['under'] = True
