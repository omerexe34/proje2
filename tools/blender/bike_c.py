"""FISEK: carbon in front, raw aluminium behind -> assets/models/bike_c.glb

    PY=python3      # 3.13 with tools/bake/requirements.txt
    $PY tools/blender/bike_c.py                      # everything; --fast, --warm, --parts and --out as in bike.py
    $PY tools/blender/bike_c.py --kin                # table of the rear suspension
    $PY tools/blender/bike_c.py --check              # what touches what over the travel

Fork, wheels, drivetrain, brakes, bar, saddle and the writer come from bike.py; adopt() hands it the pivots of this frame.

Rear suspension   Horst link: the chain stay turns about L1 above the bottom bracket and carries the seat stay with the axle at L2, in front of and below the axle.
                  The seat stay pushes a short rocker (U1 on the seat tube, U2 at the stay), its upper corner K drives the shock forward to M on the down tube.
                  The shock lies nearly level. Same solver as src/render/bikeRig.js (kind 'vpp', eye 'upper').
Front triangle    One field: every tube follows a curve with continuous curvature (Spine), its section is a polygon with softened corners (ctube), joints are blends
                  with continuous curvature, too (smin3). So long reflections run through without kinks.
Rear end          Lofted tubes, welded to forgings; stacked beads on every joint.
"""
import os, sys, math, hashlib, inspect, argparse
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bike as B
import bkit
import frame_kit as FK
from bike import (A, FA, S0, SU, SF, Q, Geo, cat, grid, lathe, sweep, catm, boxg, bolt, plate, circle, round_poly, basis, union, cut, both, mir, cyl, cylz, ell, boxf, prism, ext2, smax,
                  rbox2, tube, sculpt, raysurf, shell, grad, chunked, face_normals, circ2, cap2, U2, outline, pair, over, raster, log, poly2)

# ======================================================================================================================
# Pivots (side view, suspension extended)
# ======================================================================================================================
L1 = np.array([-.0053, .1000])                       # main pivot: chain stay on the frame
L2 = np.array([-.3861, -.0200])                      # Horst link: chain stay and seat stay
U1 = np.array([.0052, .2384])                        # rocker on the seat tube
U2_ = np.array([-.1050, .2934])                      # rocker and seat stay
K = np.array([-.0235, .3249])                        # rocker and shock
M = np.array([.1954, .2775])                         # shock on the down tube
TRAVEL = .200
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-15)


def rot2(p, o, a): c, s = math.cos(a), math.sin(a); d = np.asarray(p, float) - o; return np.asarray(o, float) + np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]], -1)


def pose(a):
    """Chain stay turned by a -> where everything is. Angles in rad from the extended position."""
    l = rot2(L2, L1, a); r1, r2 = np.linalg.norm(U2_ - L2), np.linalg.norm(U2_ - U1); v = U1 - l; D = np.linalg.norm(v); e = (D * D + r1 * r1 - r2 * r2) / (2 * D); h = math.sqrt(max(r1 * r1 - e * e, 0)); w0 = U1 - L2; side = math.copysign(1, w0[0] * (U2_ - L2)[1] - w0[1] * (U2_ - L2)[0])
    u = l + (e * v + side * h * np.array([-v[1], v[0]])) / D; an = lambda p, q: math.atan2(p[0] * q[1] - p[1] * q[0], p @ q); th, up = an(U2_ - L2, u - l), an(U2_ - U1, u - U1); k = rot2(K, U1, up)
    return dict(a=a, l=l, u=u, th=th, up=up, k=k, ax=l + rot2(A - L2, (0, 0), th), len=float(np.linalg.norm(k - M)), sh=an(K - M, k - M))


def kin(rear):
    lo, hi = -.70, .02
    for _ in range(40): m = (lo + hi) / 2; lo, hi = (m, hi) if pose(m)['ax'][1] - A[1] > rear else (lo, m)
    return pose((lo + hi) / 2)


def kin_table():
    t = np.linspace(0, TRAVEL, 21); r = [kin(x) for x in t]; s = np.array([q['len'] for q in r]); lr = 1 / -np.gradient(s, t); d = math.degrees
    print(' travel  leverage  shock   axle x    seat stay  chain stay  rocker  shock angle')
    for x, q, l in zip(t, r, lr): print(f"{x * 1000:6.0f}  {l:7.2f}  {q['len'] * 1000:6.1f}  {q['ax'][0] * 1000:7.1f}  {d(q['th']):8.1f}  {d(q['a']):9.1f}  {d(q['up']):8.1f}  {d(q['sh']):8.1f}")
    print(f'stroke {1000 * (s[0] - s[-1]):.1f} mm, eye to eye {1000 * s[0]:.1f} mm, chain {B.N_LINKS} links')


# ======================================================================================================================
# Layout: tubes as rows, the rest hangs on them
# ======================================================================================================================
ST_AX = np.array([-.1087, .4070]), unit(np.array([-.5794, 1.0]))      # a point of the axis of the seat tube, its direction up
st_at = lambda y: ST_AX[0] + ST_AX[1] * (y - ST_AX[0][1]) / ST_AX[1][1]
MT, CL = st_at(.4350), st_at(.4880)                   # top of the seat tube, saddle clamp
MD = ST_AX[1]
SAD_D = np.array([.0120, .0100])                      # the saddle sits this much further forward and up than on the other frames: room for the tyre
HT_ROWS = [(B.T_HT0, .0292), (.603, .0286), (.630, .0268), (.662, .0260), (.680, .0268), (B.T_HT1, .0272)]
# stays, right side: x, y, z, half height, half width, corner radius
CS_ROWS = [(-.0560, .0800, .0418, .0150, .0068, .0026), (-.1000, .0590, .0438, .0150, .0068, .0026), (-.1400, .0432, .0446, .0146, .0070, .0026), (-.2000, .0240, .0508, .0140, .0076, .0026), (-.2800, .0040, .0664, .0134, .0078, .0026), (-.3440, -.0095, .0806, .0134, .0076, .0026)]
SS_ROWS = [(-.1260, .2766, .0434, .0122, .0062, .0024), (-.1800, .2342, .0452, .0136, .0066, .0026), (-.2400, .1850, .0504, .0142, .0072, .0026), (-.3000, .1342, .0608, .0140, .0072, .0026), (-.3600, .0808, .0764, .0130, .0072, .0026), (-.3930, .0505, .0862, .0126, .0070, .0026)]
ARM_Z = (.0345, .0472)                                # arms of the chain stay at the main pivot, from / to
RK_Z = (.0240, .0345)                                 # rocker plates
SE_Z = (.0352, .0496)                                 # upper eye of the seat stay
CK_Z = (.0504, .0554)                                 # the outer cheek of the rocker beside that eye
HL_Z = (.0735, .0885)                                 # tongue of the dropout in the fork of the chain stay
PORTS = {'hose0': (.4470, .5060), 'hose1': (.4380, .4930)}              # x, y of the cable ports on the right side of the head tube


def chain_circles(da=0.0): return [(np.zeros(2), B.rad(B.N_RING), 1), (B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + da), math.sin(B.CAGE_A + da)]), B.rad(B.N_JOCKEY), 1), (B.DG, B.rad(B.N_JOCKEY), -1), (A, B.rad(B.N_COG), 1)]


def adopt():
    """What bike.py has to know about this frame."""
    B.CAGE_L, B.CAGE_A, B.chain_circles = .0680, math.radians(-97), chain_circles; B.CAGE_DA, B.N_LINKS = B.solve_cage(); B.DT_ = B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + B.CAGE_DA), math.sin(B.CAGE_A + B.CAGE_DA)])
    B.SS_ROWS = B.CS_R = B.CS_L = [(*r[:3], *r[3:]) for r in SS_ROWS]
    D = (K - M) / np.linalg.norm(K - M); N = np.array([D[1], -D[0]]); N = N if N[1] > 0 else -N                      # can on the upper side
    B.U, B.M, B.SH_D, B.SH_N, B.SH_L = M, K, D, N, float(np.linalg.norm(K - M)); B.SH_B = np.array([[N[0], 0, D[0]], [N[1], 0, D[1]], [0, 1, 0.0]]); B.SPRING0, B.SPRING1 = SHOCK.s0, SHOCK.s1
    none = lambda *a, **k: Geo(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3, 3)))
    for n in ('g_idler', 'g_idler_hub', 'g_idler_disc', 'g_idler_guard', 'g_pivot_bolt'): setattr(B, n, none)
    B.g_collar_bolt, B.g_swing_lines = g_collar_bolt, g_swing_lines; B.g_guide, B.g_chain_guides, B.g_guide_bolts = lambda: FK.skid(keep=lambda x, y: np.hypot(x - L1[0], y - L1[1]) - .0176), lambda: FK.slider(B.chain_circles(B.CAGE_DA)), lambda: FK.skid_bolts((45, 165, -75))
    N_ = B.NODES; N_.pop('Idler', None); o = {'Swingarm': (*L2, 0), 'Rocker': (*U1, 0), 'Link': (*L1, 0), 'ShockBody': (*M, 0), 'ShockShaft': (*K, 0), 'JockeyT': (*B.DT_, 0)}
    for n, p in o.items(): N_[n] = (N_[n][0], p)
    N_['ShockSpring'] = ('ShockBody', (*(M + D * B.SPRING0), 0), math.atan2(-D[1], -D[0]) - math.pi / 2); s = N_['saddle']; N_['saddle'] = (s[0], tuple(np.array(s[1]) + [*SAD_D, 0]))
    for h, q in PORTS.items(): a, b, r, p = B.HOSES[h]; e = np.array([*q, .03]); B.HOSES[h] = (a, b, r, [p[0], p[1], B.hose_bend(h, e), e])
    c = B.RIG['chain']; c.pop('idler', None); f5 = lambda v: [round(float(q), 6) for q in v]
    for k in 'PTSRU': B.RIG.pop(k, None)
    B.RIG.update(kind='vpp', eye='upper', M=f5(M), L1=f5(L1), L2=f5(L2), U1=f5(U1), U2=f5(U2_), K=f5(K), spring=[B.SPRING0, round(B.SPRING1, 5)]); c.update(links=B.N_LINKS, cage=[B.CAGE_L, round(B.CAGE_A + B.CAGE_DA, 6)], guide=f5(B.DG)); hoses()
    B.CLUSTERS[0] = tuple(n for n in B.CLUSTERS[0] if n != 'Idler')


PIECES = 'dtg', 'stay', 'can', 'rate', 'link', 'saddle', 'zapt', 'mech', 'post', 'brush', 'blast'          # pictures that this file needs


def atlas(whole):
    """The atlas of this file: only its own pictures, or with those of the shared parts."""
    B.PATCH.update(brush=(*BR, 2400), blast=(*BL, 1800)); B.ART.update(brush=art_brush, blast=art_blast)
    if not whole: B.PATCH['stay'] = (.210, .060, 1300); B.ART.update(dtg=art_guard, stay=art_ribs)      # own rubber
    old = B.atlas_uv; B.ATLAS_N = B.ATLAS_N if whole else 1024
    B.ATLAS_K, B.ATLAS = B.pack_atlas({k: v for k, v in B.PATCH.items() if whole or k in PIECES}, B.ATLAS_N); B.atlas_uv = lambda name, u, v: old(name, u, v) if name in B.ATLAS else np.zeros((*np.broadcast_shapes(np.shape(u), np.shape(v)), 2)); log(f'atlas {B.ATLAS_N}, scale {B.ATLAS_K:.3f}')


def art_brush():
    """Polished aluminium: the last fine streaks along u, a pattern that repeats every half picture."""
    from scipy.ndimage import gaussian_filter
    p = B.Art('brush', '#ffffff', .18, 1.0); W, H = BR; h, w = int(H / 2 / p.px), int(W / 2 / p.px); r = np.random.default_rng(7); n = lambda a, b: (lambda q: q / q.std())(gaussian_filter(r.standard_normal((h, w)), (a, b), mode='wrap')); t = lambda q: q[(p.Y / (H / 2) * h).astype(int) % h, (p.X / (W / 2) * w).astype(int) % w]
    fine, wide = t(n(.45, .011 / p.px)), t(n(1.6, .020 / p.px)); p.c *= np.clip(.965 + .014 * fine + .010 * wide, 0, 1)[..., None]; p.r = np.clip(.17 + .016 * fine + .014 * wide, .10, .4); p.z = 1.6e-6 * fine; return p


def art_blast():
    """Forged and glass blasted aluminium: a fine even grain, a pattern that repeats every half picture."""
    from scipy.ndimage import gaussian_filter
    p = B.Art('blast', '#ffffff', .31, 1.0); W, H = BL; h, w = int(H / 2 / p.px), int(W / 2 / p.px); r = np.random.default_rng(3); n = lambda a: (lambda q: q / q.std())(gaussian_filter(r.standard_normal((h, w)), a, mode='wrap')); t = lambda q: q[(p.Y / (H / 2) * h).astype(int) % h, (p.X / (W / 2) * w).astype(int) % w]
    fine, wide = t(n(.55)), t(n(9)); p.c *= np.clip(.97 + .010 * fine + .008 * wide, 0, 1)[..., None]; p.r = np.clip(.31 + .012 * fine + .012 * wide, .2, .7); p.z = 1.2e-6 * fine; return p


GL, GW, G_TIP = .3802, .0525, (.034, .010)           # the guard of the down tube laid flat: length, width; how far its corners stay behind the point in front and at the bottom bracket


def art_guard():
    """Guard of the down tube, moulded: flames that shoot forward from the bottom bracket, the name, arrows in the point. x from the bottom bracket forward, y to the rider's right, as one reads it from below."""
    p = B.Art('dtg', '#1b1c1e', .84); x, y = (1 - p.X / p.W) * GL, (p.Y / p.H - .5) * GW; to = lambda ps: [np.stack([(1 - q[:, 0] / GL) * p.W, (q[:, 1] / GW + .5) * p.H], 1) for q in (np.asarray(k, float) for k in ps)]; cv = lambda d: np.clip(.5 - d / .0011, 0, 1); w = np.abs(y) / (GW / 2)
    e = np.minimum.reduce([GW / 2 - np.abs(y), (GL - G_TIP[0] * w ** 1.5 - x) * .72, x - G_TIP[1] * w ** 1.5]); p.ink(cv(np.abs(e - .0034) - .0009), '#36373b', .62, z=.0009); up = lambda ps, z=.0014: p.put(to(ps), '#3c3d42', .56, z=z)
    up([needle((a, b), (c, d), t, .24) for a, b, c, d, t in ((.030, -.0180, .112, -.0186, .0068), (.022, -.0092, .150, -.0098, .0078), (.030, .0000, .126, .0000, .0078), (.022, .0092, .158, .0098, .0078), (.030, .0180, .104, .0186, .0068))]); P_, W = word('FİŞEK', .0260, gap=.165, sx=1.16); up([q + (.236 - W / 2, -.0130) for q in P_], .0016)
    return up([[(q, 0), (q - .0125, .0150), (q - .0195, .0150), (q - .0075, 0), (q - .0195, -.0150), (q - .0125, -.0150)] for q in (.330, .345, .360)])


def art_ribs():
    """Guard of the chain stay: blocks like arrowheads, one behind the other."""
    p = B.Art('stay', '#1f2022', .84); L = .0125; Y = np.abs(p.Y - p.H / 2); q = np.mod(p.X + Y * .55, L) - L / 2; e = np.minimum.reduce([p.X, p.W - p.X, p.H / 2 - Y]); cv = lambda d: np.clip(.5 - d / .0012, 0, 1); d = np.maximum.reduce([np.abs(q) - L * .31, Y - .0215 + np.abs(q) * .9, .0060 - e]); p.ink(cv(d), '#36373b', .58, z=.0019); return p.ink(cv(np.abs(e - .0030) - .0008), '#303135', .64, z=.0008)


def hoses(): B.RIG['hoses'] = [{'a': a, 'b': b, 'r': r, 'p': [[round(float(v), 5) for v in q] for q in p]} for a, b, r, p in B.HOSES.values()]


# ---- cache: like bike.cached, but it follows names through both files
def footprint(fn, seen=None):
    seen = {} if seen is None else seen; fn = getattr(fn, '__wrapped__', fn); key = fn.__module__ + '.' + fn.__qualname__
    if key in seen: return ''
    seen[key] = 1; out = [inspect.getsource(fn)]; stack = [m.__code__ for m in vars(fn).values() if inspect.isfunction(m)] if inspect.isclass(fn) else [fn.__code__]; names = set(); space = vars(sys.modules[fn.__module__])
    while stack: c = stack.pop(); names |= set(c.co_names); stack += [q for q in c.co_consts if inspect.iscode(q)]
    for n in sorted(names):
        v = space.get(n, getattr(B, n, None))
        if n in ('log', 'DEADLINE', 'CACHE', 'T0', 'NODES', 'MATS', 'PARTS', 'RIG', 'HOSES', 'B') or v is None: continue
        if inspect.isfunction(v) or inspect.isclass(v):
            if v.__module__ in (__name__, 'bike'): out.append(footprint(v, seen))
        elif isinstance(v, (np.ndarray, list, tuple, dict, float, int, str)) and n not in seen: seen[n] = 1; out.append(n + repr(v))
    return '\n'.join(out)


def cached(fn):
    def w(*a, **k):
        key = hashlib.sha1((footprint(fn) + repr(a) + repr(sorted(k.items()))).encode()).hexdigest()[:16]; path = os.path.join(B.CACHE, f'c_{fn.__name__}_{key}.npz')
        if os.path.exists(path):
            with np.load(path) as z: return Geo(z['V'], z['F'], z['N'], z['UV'] if 'UV' in z else None, z['C'] if 'C' in z else None)
        if B.DEADLINE[0] and B.time.time() - B.T0 > B.DEADLINE[0]: raise B.OutOfTime(fn.__name__)
        t = B.time.time(); g = fn(*a, **k)
        if g.N is None: g.normals()
        os.makedirs(B.CACHE, exist_ok=True); np.savez(path + '.tmp.npz', **{n: v for n, v in dict(V=g.V, F=g.F, N=g.N, UV=g.UV, C=g.C).items() if v is not None}); os.replace(path + '.tmp.npz', path); log(f'  {fn.__name__}: {g.tris} tris in {B.time.time() - t:.1f}s'); return g
    w.__name__ = fn.__name__; w.__wrapped__ = fn; return w


# ======================================================================================================================
# Front triangle: one outline in the side view, a rim, one smooth sheet
# ======================================================================================================================
def smin3(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * h * k / 6
def smax3(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.maximum(a, b) + h * h * h * k / 6


class Spine:
    """Curve in the side view through rows (x, y, values ...), curve and values with continuous curvature."""
    def __init__(s, rows):
        R = np.array(rows, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[:, :2], axis=0), axis=1))]; s.c = CubicSpline(t, R[:, :2], bc_type='natural'); s.v = CubicSpline(t, R[:, 2:], bc_type='natural'); s.L = t[-1]
        s.t = np.linspace(0, s.L, max(60, int(s.L / .003))); s.X = s.c(s.t); s.tree = cKDTree(s.X); s.d1, s.d2 = s.c.derivative(1), s.c.derivative(2); m = s.d1(s.L / 2); s.sg = 1.0 if m[0] > 0 else -1.0
    def near(s, p):
        """Nearest place on the curve: parameter, height above the curve, distance beyond its ends."""
        _, i = s.tree.query(p); t = s.t[i]
        for _ in range(4): q = s.c(t) - p; a = s.d1(t); aa = (a * a).sum(1); t = np.clip(t - (q * a).sum(1) / np.maximum(aa + (q * s.d2(t)).sum(1), .3 * aa), 0, s.L)
        T = unit(s.d1(t)); q = p - s.c(t); e = (q * T).sum(1); return t, (q[:, 1] * T[:, 0] - q[:, 0] * T[:, 1]) * s.sg, np.where(t <= 0, -e, np.where(t >= s.L, e, -np.minimum(t, s.L - t)))


def step5(x): x = np.clip(x, 0, 1); return x * x * x * (x * (6 * x - 15) + 10)


# x, y | above, below the axis | half width | upper edge: depth of the crease, half width of the face | lower edge: the same | crown of the side
D_ROWS = [(.4917, .5553, .0340, .0310, .0268, .0150, .0125, .0160, .0115, .0010), (.4262, .4640, .0365, .0328, .0286, .0165, .0125, .0180, .0105, .0018), (.3400, .3572, .0372, .0352, .0304, .0170, .0125, .0185, .0110, .0024),
          (.2400, .2415, .0375, .0375, .0320, .0172, .0130, .0190, .0115, .0026), (.1500, .1396, .0390, .0385, .0338, .0175, .0140, .0190, .0130, .0022), (.0800, .0640, .0400, .0380, .0355, .0170, .0160, .0185, .0150, .0014),
          (.0240, .0175, .0350, .0345, .0366, .0150, .0190, .0160, .0180, .0010), (-.0040, .0040, .0270, .0280, .0370, .0140, .0210, .0140, .0210, .0008)]
T_ROWS = [(.4830, .5800, .0262, .0280, .0258, .0130, .0125, .0150, .0100, .0006), (.4100, .5472, .0232, .0240, .0246, .0130, .0125, .0140, .0100, .0012), (.2800, .4940, .0212, .0212, .0238, .0128, .0120, .0132, .0095, .0014),
          (.1200, .4340, .0204, .0204, .0224, .0122, .0110, .0124, .0090, .0012), (-.0100, .3875, .0204, .0204, .0206, .0118, .0100, .0118, .0085, .0010), (-.0861, .3610, .0200, .0200, .0196, .0110, .0095, .0110, .0085, .0008)]
_s = lambda y, f, r, h, d, z, c: (*st_at(y), f, r, h, d, z, d, z, c)
S_ROWS = [_s(.0600, .0300, .0320, .0300, .0190, .0130, .0010), _s(.1500, .0262, .0260, .0252, .0160, .0115, .0012), _s(.2384, .0245, .0200, .0216, .0140, .0100, .0012), _s(.3100, .0180, .0178, .0196, .0120, .0085, .0010), _s(.3700, .0176, .0176, .0190, .0110, .0085, .0008), _s(.4070, .0176, .0176, .0180, .0110, .0080, .0006), _s(.4350, .0176, .0176, .0176, .0115, .0080, .0008), _s(.4650, .0176, .0176, .0176, .0115, .0080, .0008)]
G_ROWS = [(-.1085, .4256, .0075, .0075, .0168, .0052, .0085, .0052, .0085, .0003), (-.0600, .4215, .0068, .0068, .0165, .0050, .0085, .0050, .0085, .0003), (.0240, .4060, .0085, .0085, .0180, .0060, .0090, .0060, .0090, .0003)]
FOOT, ALONG = np.array([-.7513, .6600]), np.array([.6600, .7513])      # square to the down tube towards the shock, and along it
HT_END = .5480, .7300


def fill(loops, pts):
    """Triangles between closed lines (the first one outside) and through the points pts; the points of the lines come first."""
    from mathutils.geometry import delaunay_2d_cdt
    from mathutils import Vector
    V = np.vstack([*loops, pts]); E, o, k = [], 0, 50.0
    for l in loops: n = len(l); E += [(o + i, o + (i + 1) % n) for i in range(n)]; o += n
    v, _, f, src, _, _ = delaunay_2d_cdt([Vector(q) for q in (V * k).tolist()], E, [], 0, 1e-7); P = np.array([tuple(q) for q in v]) / k; F = np.array(f, int); m = P[F].mean(1); ok = FK.inside(loops[0], m)
    for l in loops[1:]: ok &= ~FK.inside(l, m)
    new = [i for i, q in enumerate(src) if not len(q)]; R = np.array([q[0] if len(q) else len(V) + new.index(i) for i, q in enumerate(src)])
    if new: log(f'    fill: {len(new)} new points'); V = np.vstack([V, P[new]])
    return V, R[F[ok]]


class Edge:
    """One closed outline of the front with the profile of its rim. Everything is a periodic spline of the arc length, so the surface has exact normals everywhere."""
    def __init__(s, P, N, L, par, sheet):
        s.L = L[-1]; s.l = L; w = lambda q: np.concatenate([q, q[:1]]); s.X = CubicSpline(L, w(P), bc_type='periodic'); d = s.X(L[:-1], 1); n = unit(np.stack([d[:, 1], -d[:, 0]], 1)); s.sg = np.sign((n * N).sum(1).mean()); s.par = CubicSpline(L, w(par), bc_type='periodic'); s.sheet = sheet
    def at(s, u): d = s.X(u, 1); return s.X(u), unit(np.stack([d[:, 1], -d[:, 0]], 1)) * s.sg
    def prof(s, u):
        """Points (n, 7, 3) of the profile and its tangents: middle, end of the outer face, its rounded edge, chamfer (2), crease, the sheet behind it."""
        X, N = s.at(u); D, z0, rd, r = s.par(u).T; k = np.maximum(rd, 0)[:, None, None]; st = lambda a, b: np.stack([a + 0 * D, b + 0 * D], 1); H = lambda d: s.sheet(X - N * d[:, None]); G = st(D, H(D)); E = st(.00045, z0); a = np.minimum(.0050, .45 * z0); d2 = G - E; l = np.linalg.norm(d2, axis=1); d2 /= l[:, None]; b = np.minimum(.0050, .36 * l); c = np.minimum(.0026, .28 * l)
        e = G[:, 0] + c; S = st(e, H(e)); d3 = unit(S - G); A0 = st(.00045 * ((z0 - a) / z0) ** 2, z0 - a); d1 = unit(st(.0009 * (z0 - a) / z0 ** 2, np.ones(len(D)))); A1 = E + d2 * b[:, None]; q2 = lambda t, p, m, q: (1 - t) ** 2 * p + 2 * t * (1 - t) * m + t * t * q; dq = lambda t, p, m, q: unit((1 - t) * (m - p) + t * (q - m)); C0 = G - d2 * c[:, None]
        P = np.stack([st(0, 0), A0, q2(.5, A0, E, A1), A1, C0, q2(.5, C0, G, S), S], 1); T = np.stack([st(0, 1), d1, dq(.5, A0, E, A1), d2, d2, dq(.5, C0, G, S), d3], 1)
        f = np.linspace(0, 1, 7)[None] * np.arccos(np.clip(1 - e / r, -1, 1))[:, None]; ci = np.stack([r[:, None] * (1 - np.cos(f)), S[:, 1:] / np.sin(f[:, -1:]) * np.sin(f)], -1); P = P * (1 - k) + ci * k; T = unit(T * (1 - k) + np.stack([np.sin(f), np.cos(f)], -1) * k)
        return np.concatenate([X[:, None] - N[:, None] * P[..., :1], P[..., 1:]], -1), np.concatenate([-N[:, None] * T[..., :1], T[..., 1:]], -1)
    def surf(s, u, e=2e-4):
        """Points and normals (n, 7, 3) at the places u."""
        P, T = s.prof(u); a, b = s.prof(u + e)[0], s.prof(u - e)[0]; N = np.cross(a - b, T) * s.sg; n = np.linalg.norm(N, axis=-1, keepdims=True); N = N / np.maximum(n, 1e-15); N[:, 0, 2] = 0; N[:, 0] = unit(N[:, 0]); N[:, 6] = s.sheet.nrm(P[:, 6, :2]); return P, N


class Sheet:
    """Half width of the front as one smooth function of the side view: a thin plate with continuous curvature through the middle lines of the tubes."""
    def __init__(s, pts):
        from scipy.interpolate import RBFInterpolator
        p = np.asarray(pts, float); s.f = RBFInterpolator(p[:, :2] * 10, p[:, 2] * 100, kernel='cubic', smoothing=p[:, 3])
    def __call__(s, q): return s.f(np.asarray(q, float).reshape(-1, 2) * 10) / 100
    def nrm(s, q, h=3e-4): g = np.stack([(s(q + d) - s(q - d)) / (2 * h) for d in np.eye(2) * h], -1); return unit(np.c_[-g, np.ones(len(q))])


class Front:
    """The carbon front. The outline is a smooth union of the tubes in the side view; from it a rim turns in over a chamfer to a crease; behind the crease lies one smooth sheet."""
    hr = CubicSpline([x[0] for x in HT_ROWS], [x[1] for x in HT_ROWS], bc_type='natural'); _i = None
    def __init__(s): s.t = {n: Spine(r) for n, r in (('dt', D_ROWS), ('tt', T_ROWS), ('st', S_ROWS), ('gu', G_ROWS))}
    @classmethod
    def get(c):
        if c._i is None: c._i = c(); c._i.make()
        return c._i
    def half_up(s, p): t = s.t['dt']; return float(t.v(t.near(np.asarray(p, float)[None])[0])[0, 0])
    def tube(s, n, q): sp = s.t[n]; t, w, e = sp.near(q); v = sp.v(t); T = (v[:, 0] + v[:, 1]) / 2; return t, w - (v[:, 0] - v[:, 1]) / 2, e, v, T
    def all(s, q):
        q = np.asarray(q, float).reshape(-1, 2); R = {n: s.tube(n, q) for n in s.t}; a = {n: smax3(np.abs(m) - T, e, .003) for n, (t, m, e, v, T) in R.items()}; r = q - S0; ht, hw = r @ SU, r @ SF; hr = s.hr(np.clip(ht, .580, .697)); a['ht'] = smax3(np.abs(hw) - hr, np.abs(ht - sum(HT_END) / 2) - (HT_END[1] - HT_END[0]) / 2, .003)
        bb = cap2(np.zeros(2), L1, .0312, .0208)(q[:, 0], q[:, 1]); web = poly2([(.4900, .5800), (.4060, .5480), (.4060, .4340), (.4900, .5000)])(q[:, 0], q[:, 1])
        on = lambda x, w: 1e-4 + step5(.5 + x / w)                       # a blend that only lives on one side of a tube: the other edge stays straight
        f = smin3(a['dt'], a['st'], .062 * on(R['dt'][1] + .004, .030)); f = smin3(f, bb, .034); f = smin3(f, poly2([(-.0010, .0960), (.0010, .1090), (.0300, .1560), (.0600, .1200), (.0400, .0600)])(q[:, 0], q[:, 1]), .030); f = smin3(f, a['tt'], .046 * on(R['st'][1] + .003, .020)); f = smin3(f, web, .050); f = smin3(f, a['gu'], .0165); f = smin3(f, a['ht'], .009 + .016 * step5((ht - .600) / .040)); return f, R, a, bb, ht, hw, hr
    def f2(s, q): return s.all(q)[0]
    def grad2(s, q, h=1.5e-4): return np.stack([(s.f2(q + d) - s.f2(q - d)) / (2 * h) for d in np.eye(2) * h], 1)
    def params(s, P, N):
        """Depth of the crease, half width of the outer face, roundness, radius: what every place of an outline asks for."""
        f, R, a, bb, ht, hw, hr = s.all(P - N * .004); pick = lambda n: (lambda v, up: np.stack([np.where(up, v[:, 3], v[:, 5]), np.where(up, v[:, 4], v[:, 6])], 1))(R[n][3], R[n][1] > 0)
        A_ = np.stack([a['dt'], a['tt'], a['st'], a['gu'] + .002, bb + .003, a['ht']], 1); w = np.argmin(A_, 1); V = np.stack([pick('dt'), pick('tt'), pick('st'), pick('gu'), np.tile([.0095, .0195], (len(P), 1)), np.stack([hr * .92, 0 * hr + .010], 1)], 1)[np.arange(len(P)), w]; return np.c_[V, (w == 5) * 1.0, np.where(w == 5, hr, .030)], w
    def make(s, h=.0013):
        from skimage.measure import find_contours
        from scipy.ndimage import gaussian_filter1d
        x, y = np.arange(-.175, .565, h), np.arange(-.055, .665, h); X, Y = np.meshgrid(x, y); F = np.concatenate([s.f2(q) for q in np.array_split(np.c_[X.ravel(), Y.ravel()], 8)]).reshape(X.shape); s.sheet = Sheet(s.guides()); s.e = []
        for c in find_contours(F, 0):
            P = np.c_[x[0] + c[:-1, 1] * h, y[0] + c[:-1, 0] * h]
            if len(P) < 30 or np.linalg.norm(c[0] - c[-1]) > 1e-6: continue
            L = lambda P: np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1))]; l = L(P); n = int(l[-1] / .0012); P = np.stack([np.interp(np.arange(n) * l[-1] / n, l, np.r_[P[:, i], P[:1, i]]) for i in (0, 1)], 1)
            for _ in range(3): g = s.grad2(P); P = P - (s.f2(P) / np.maximum((g * g).sum(1), .2))[:, None] * g
            P = gaussian_filter1d(P, 1.2, axis=0, mode='wrap'); o = 1 - step5((np.hypot(*P.T) - .040) / .025)[:, None]; P = P * (1 - o) + o * gaussian_filter1d(P, .0085 / .0012, axis=0, mode='wrap'); N = unit(s.grad2(P)); par, w = s.params(P, N); sig = .0100 / (l[-1] / n); par = gaussian_filter1d(par, sig, axis=0, mode='wrap'); s.e.append(Edge(P, N, L(P), par, s.sheet))
        s.e.sort(key=lambda e: -e.L)
    def guides(s):
        """x, y, half width, softness."""
        out = []
        for n, lo, hi, sm in (('dt', .02, .93, .002), ('tt', .16, .86, .002), ('st', .30, 1.0, .002), ('gu', .10, .80, .01)):
            sp = s.t[n]; t = np.linspace(sp.L * lo, sp.L * hi, max(3, int(sp.L * (hi - lo) / .030))); X, d, v = sp.c(t), unit(sp.d1(t)), sp.v(t); nn = np.stack([-d[:, 1], d[:, 0]], 1) * sp.sg
            for k in (-.62, 0, .62): q = X + nn * (k * np.where(k > 0, v[:, 0], v[:, 1]))[:, None]; out.append(np.c_[q, v[:, 2] - v[:, 7] * k * k, np.full(len(q), sm)])
        for t in (.590, .612, .634, .656, .678, .692):
            for w in (-.004, .004): out.append(np.array([[*(S0 + SU * t + SF * w), float(s.hr(t)), .001]]))
        out.append(np.array([(*L1, .0288, .002), (.0120, .0930, .0296, .002), (-.008, .080, .0304, .002), (.004, .114, .0288, .002), (-.003, .052, .0338, .002), (.0, .0, .0368, .002), (-.018, .010, .0366, .002), (.010, -.018, .0368, .002)])); g = np.vstack(out); g[:, 3] *= 12      # soft guides: the plan is a wish, a surface without bumps the law
        for c, r, k in (((0, .090), .10, 6), ((.450, .520), .09, 5), ((-.020, .410), .06, 5)): g[:, 3] *= 1 + (k - 1) * np.exp(-((g[:, :2] - c) ** 2).sum(1) / r ** 2)      # softest where tubes meet
        return g
    def hit(s, x, y):
        """Point and normal of the right side at x, y."""
        if not hasattr(s, 'solid'): s.solid = FK.Solid(*[g for g, _, _ in s.mesh()])
        p, _ = s.solid.ray([(x, y, .2)], [(0, 0, -1.0)]); _, n = s.solid.near(p); n = s.sheet.nrm(p[:, :2]) if abs(p[0, 2] - s.sheet(p[:, :2])[0]) < 1e-3 else n; return p[0], n[0] * np.sign(n[0, 2])
    def span(s, i, p, q):
        """The stretch of outline i between the places next to p and q."""
        e = s.e[i]; u = np.linspace(0, e.L, 4000); X = e.X(u); a, b = (u[np.argmin(np.linalg.norm(X - np.asarray(o, float), axis=1))] for o in (p, q)); a, b = min(a, b), max(a, b); return (a, b) if b - a < e.L / 2 else (b, a + e.L)
    def strip(s, i, u0, u1, th=.003, to=4.0, step=.012, uv=None, tips=(0, 0)):
        """A shell of thickness th over the rim of outline i, from side to side up to the point `to` of the profile, with rounded borders. tips: how far the borders stay behind the middle at the two ends."""
        e = s.e[i]; j = np.r_[np.arange(0, math.ceil(to)), to, to]; a = np.minimum(np.floor(j).astype(int), 5); f = j - a; P = e.surf(np.array([(u0 + u1) / 2]))[0][0]; c = np.interp(j, np.arange(7), np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); w = (c / c[-1]) ** 1.5
        n = max(3, int((u1 - u0) / step)); row = lambda a, b: np.r_[a, a + .0003, a + .0014, np.linspace(a + .003, b - .003, n), b - .0014, b - .0003, b]; k = np.r_[-.12, .62, .94, np.ones(n), .94, .62, -.12]; u = np.stack([row(u0 + tips[0] * q, u1 - tips[1] * q) for q in w], 1)
        P, N = (np.stack(q, 1) for q in zip(*[[q[:, a_] * (1 - f_) + q[:, a_ + 1] * f_ for q in e.surf(u[:, m])] for m, (a_, f_) in enumerate(zip(a, f))])); N = unit(N)
        t = np.ones(len(j)); t[-1] = -.12; t[-2] = .80; X = P + N * th * np.minimum(k[:, None], 1)[..., None] * t[None, :, None]; two = lambda q, m=1.0: np.concatenate([q[:, :0:-1] * m, q], 1); X, NN, u, c = two(X, [1, 1, -1]), two(N, [1, 1, -1]), two(u), np.r_[-c[:0:-1], c]; g = B.grid(X, angle=36); n, m = X.shape[:2]; w, _ = face_normals(g.V, g.F); near = cKDTree(X.reshape(-1, 3)).query(g.V)[1]
        if (w * NN.reshape(-1, 3)[near[g.F[:, 0]]]).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = -g.N[:, ::-1]
        if uv: q = near[g.F]; g.UV = B.atlas_uv(uv, (u.reshape(-1)[q] - u0) / (u1 - u0), c[q % m] / (2 * c[-1]) + .5)
        return g
    def places(s, e, amax=17.0, lmax=.070):
        """Places along an outline: close where it bends."""
        n = int(e.L / .001); u = np.arange(n) * e.L / n; _, N = e.at(u); th = np.unwrap(np.arctan2(N[:, 1], N[:, 0])); du = e.L / n; k = np.abs(np.gradient(np.r_[th[-3:] - round((th[-1] - th[0]) / (2 * math.pi)) * 2 * math.pi, th, th[:3] + round((th[-1] - th[0]) / (2 * math.pi)) * 2 * math.pi], du))[3:-3]; w = np.clip(math.radians(amax) / np.maximum(k, 1e-3), .0017, lmax)
        for _ in range(2):
            for d in (1, -1):
                for i in (range(1, n + 200) if d > 0 else range(n - 2, -200, -1)): w[i % n] = min(w[i % n], w[(i - d) % n] + .75 * du)
        c = np.r_[0, np.cumsum(du / w)]; m = int(round(c[-1])); return np.interp(np.arange(m) * c[-1] / m, c, np.r_[u, e.L])
    def seeds(s, bord, step=.0240):
        """Points in rows along the tubes, so that the edges of the mesh and with them the reflections run along; a loose grid in the joints."""
        out = []; tree = cKDTree(np.concatenate(bord))
        for n, lines, lo, hi in (('dt', 4, .015, .985), ('tt', 2, .10, .86), ('st', 2, .18, .97)):
            sp = s.t[n]; k = int(sp.L * (hi - lo) / step); t = np.linspace(sp.L * lo, sp.L * hi, k); X, d, v = sp.c(t), unit(sp.d1(t)), sp.v(t); nn = np.stack([-d[:, 1], d[:, 0]], 1) * sp.sg; up, dn = v[:, 0] - v[:, 3] - .0045, v[:, 1] - v[:, 5] - .0045
            for j in range(lines): w = -dn + (up + dn) * (j + .5) / lines * 1.0; out.append(X + nn * w[:, None] + (d * step * .5 if j % 2 else 0))
        P = []
        for q in out:
            q = q[(s.f2(q) < -.012) & (tree.query(q)[0] > .0060)]; q = q[cKDTree(np.concatenate(P)).query(q)[0] > .0115] if P else q; P.append(q)
        P = np.concatenate(P); g = np.arange(-60, 61); X, Y = np.meshgrid(g, g); H = np.stack([(X + .5 * (Y % 2)).ravel() * .0185, Y.ravel() * .016], 1) @ np.array([[.66, .7513], [-.7513, .66]]) + [.19, .30]; H = H[s.f2(H) < -.014]; return np.vstack([P, H[(cKDTree(P).query(H)[0] > .0155) & (tree.query(H)[0] > .0085)]])
    def bent(s, V, F):
        """Degrees between the normal a triangle shows and the true one of the sheet, at its worst place."""
        N = s.sheet.nrm(V); E = []
        for w in ((1 / 3, 1 / 3, 1 / 3), (.5, .5, 0), (0, .5, .5), (.5, 0, .5)): p, n = (sum(q[F[:, i]] * w[i] for i in range(3)) for q in (V, N)); E.append((unit(n) * s.sheet.nrm(p)).sum(1))
        return np.degrees(np.arccos(np.clip(np.min(E, 0), -1, 1)))
    def cover(s, bord, tol=.22):
        """Triangles of the outer sheet: rows along the tubes, and more points where the joints bend, until the reflections run straight."""
        P = s.seeds(bord); V, F = fill(bord, P)
        for _ in range(6):
            e = s.bent(V, F); c = V[F].mean(1); o = np.argsort(-e); o = o[e[o] > tol]; d = cKDTree(V).query(c[o])[0]; new = []
            for i, q in zip(o, d):
                if q > .0042 and all(np.hypot(*(c[i] - r)) > .0085 for r in new): new.append(c[i])
            if not new: break
            P = np.vstack([P, new]); V, F = fill(bord, P)
        log(f'  sheet: {len(P)} points inside, {len(F)} tris, normals within {s.bent(V, F).max():.2f} degrees'); return V, F
    def mesh(s):
        """Right half: [(Geo, uv in metres, 'rim' or 'side')]."""
        if not hasattr(s, 'made'): s.made = s.mesh_()
        return [(g.copy(), uv.copy(), k) for g, uv, k in s.made]
    def mesh_(s):
        out, bord = [], []
        for e in s.e:
            u = s.places(e); m = len(u); P, N = e.surf(u); w = np.arange(m + 1) % m; bord.append(P[:, 6, :2]); P, N = P[w], N[w]; v = np.c_[np.zeros(m + 1), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)]; UV = np.stack([np.repeat(np.r_[u, e.L][:, None], 7, 1), v], -1)
            I, J = [q.ravel() for q in np.meshgrid(np.arange(m), np.arange(6), indexing='ij')]; f = lambda i, j: i * 7 + j; a, b, c, d = f(I, J), f(I + 1, J), f(I + 1, J + 1), f(I, J + 1); V = P.reshape(-1, 3); alt = (np.linalg.norm(V[a] - V[c], axis=1) > np.linalg.norm(V[b] - V[d], axis=1))[:, None]; F = np.concatenate([np.where(alt, np.stack([a, b, d], 1), np.stack([a, b, c], 1)), np.where(alt, np.stack([b, c, d], 1), np.stack([a, c, d], 1))]); g = facing(V, F, N.reshape(-1, 3)); out.append((g, UV.reshape(-1, 2)[g.F], 'rim'))
        ends = [(S0 + SU * B.T_HT0, -SU, lambda r: r @ SF > -.0335), (S0 + SU * B.T_HT1, SU, lambda r: r @ SU > -.02), (MT, MD, lambda r: np.abs(r @ np.array([MD[1], -MD[0]])) < .0195)]
        V, F = s.cover(bord); V3 = np.c_[V, s.sheet(V)]; g = facing(V3, F, s.sheet.nrm(V)); out.append((g, V[g.F], 'side'))
        for o, n, on in ends: out = [(*cut_plane(g, uv, o, n, on), k) for g, uv, k in out]
        return out


def DT_AT(p): t = Front.get().t['dt']; return t.c(t.near(np.asarray(p, float)[None])[0])[0]      # the middle of the down tube beside p


def cut_plane(g, uv, o, n, on, reach=.060):
    """Cuts a mesh square to its middle plane: keeps the side where (x - o) n < 0. Only near o and where on(x - o) holds."""
    X = g.V[g.F]; m = X.mean(1)[:, :2] - o; d = (X[..., :2] - o) @ n; d[~((np.linalg.norm(m, axis=1) < reach) & on(m))] = -1; keep = d.max(1) <= 0; out = [(X[keep], g.N[keep], uv[keep])]; T = []
    for i in np.flatnonzero((d.min(1) < 0) & (d.max(1) > 0)):
        Y = np.c_[X[i], g.N[i], uv[i]]; e = d[i]; q = []
        for a in range(3):
            b = (a + 1) % 3
            if e[a] <= 0: q.append(Y[a])
            if (e[a] <= 0) != (e[b] <= 0): q.append(Y[a] + (Y[b] - Y[a]) * e[a] / (e[a] - e[b]))
        T += [np.array([q[0], q[j], q[j + 1]]) for j in range(1, len(q) - 1)]
    if T: T = np.array(T); out.append((T[..., :3], unit(T[..., 3:6]), T[..., 6:]))
    X, N, U = (np.concatenate([q[i] for q in out]) for i in range(3)); V, inv = np.unique(np.round(X.reshape(-1, 3) / 1e-7).astype(np.int64), axis=0, return_inverse=True); F = inv.reshape(-1, 3); ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); return Geo(V * 1e-7, F[ok], N[ok]), U[ok]


# ======================================================================================================================
# Paint: a firework that goes off at the bottom bracket. Black = colour 1, red = 2, green = 3, blue = 4 (lettering)
# ======================================================================================================================
_cut = lambda ps, y0: [[(x, y0 + (1 - y0) * y) for x, y in p] for p in ps]
def burst(c, r0, r1, n=8, a=0.0, long=None): return [(c[0] + r * math.cos(t), c[1] + r * math.sin(t)) for i in range(2 * n) for r, t in [((r1 if i % 2 == 0 else r0) * (1.0 if long is None or i % (2 * n // long) == 0 or i % 2 else .62), a + math.pi * i / n)]]


FAT = {  # own letters: width, polygons; capitals 1 high, everything (dot, cedilla) stays between the lines
    'F': (.92, [[(0, 0), (0, 1), (.98, 1), (.86, .745), (.34, .745), (.34, .61), (.78, .61), (.67, .365), (.34, .365), (.34, 0)]]),
    'İ': (.42, [[(.02, 0), (.02, .59), (.37, .59), (.37, 0)], burst((.195, .835), .095, .205, 8, math.pi / 8, 4)]),
    'Ş': (.92, _cut([[(.95, 1), (.15, 1), (0, .86), (0, .52), (.13, .385), (.58, .385), (.58, .235), (-.02, .235), (.10, 0), (.78, 0), (.92, .13), (.92, .48), (.79, .615), (.34, .615), (.34, .765), (.83, .765)]], .235) + [[(.66, .165), (.36, .165), (.25, .015), (.41, .015), (.31, -.14), (.70, .075), (.54, .075)]]),
    'E': (.84, [[(0, 0), (0, 1), (.90, 1), (.78, .755), (.34, .755), (.34, .62), (.76, .62), (.65, .38), (.34, .38), (.34, .245), (.86, .245), (.75, 0)]]),
    'K': (1.02, [[(0, 0), (0, 1), (.34, 1), (.34, .66), (.62, 1), (1.07, 1), (.67, .53), (1.10, 0), (.68, 0), (.34, .42), (.34, 0)]])}
ROCKET = [[(0, 1.0), (.10, .86), (.17, .66), (.19, .40), (.15, .12), (-.15, .12), (-.19, .40), (-.17, .66), (-.10, .86)], [(.205, .42), (.36, .20), (.36, -.06), (.17, .09)], [(-.205, .42), (-.36, .20), (-.36, -.06), (-.17, .09)]]      # nose up, 1 high
FLAME = [[(-.12, .05), (.12, .05), (.15, -.10), (.07, -.06), (.05, -.30), (0, -.16), (-.06, -.36), (-.07, -.08), (-.15, -.12)]]


def word(text, h, gap=.115, slant=.17, sx=1.0):
    """A word in the fat letters -> (polygons, width); stands on 0, h high. The spark on the I stays round however wide the letters are."""
    P, x = [], 0.0
    for c in text:
        w, ps = FAT[c]
        for i, p in enumerate(ps): q = np.array(p, float); m = q[:, 0].mean(); q[:, 0] = (m * sx + q[:, 0] - m) if c == 'İ' and i else q[:, 0] * sx; P.append(np.stack([q[:, 0] + x + q[:, 1] * slant, q[:, 1]], 1) * h)
        x += w * sx + gap
    return P, (x - gap + slant) * h


def needle(a, b, w, fat=.38):
    """A spark that flies from a to b: thin at both ends, w wide."""
    a, b = np.array(a, float), np.array(b, float); d = b - a; n = np.array([-d[1], d[0]]) / np.linalg.norm(d); t = np.linspace(0, 1, 13); h = w / 2 * np.where(t < fat, np.sin(np.minimum(t / fat, 1) * math.pi / 2) ** .8, np.clip(np.cos(np.clip((t - fat) / (1 - fat), 0, 1) * math.pi / 2), 0, 1) ** 1.25); X = a + d * t[:, None]; return np.vstack([X + n * h[:, None], (X - n * h[:, None])[-2:0:-1]])


def fade(q):
    """How much of the second colour covers the first one: none at the head, all of it towards the rear end and the bottom bracket."""
    t = np.clip((q[:, 0] * .80 + q[:, 1] * .60 - .085) / .43, 0, 1); return 1 - (t * t * (3 - 2 * t)) ** 1.15


def design(tag, ink):
    """The first colour runs into the second one, the name lies on both, plain, in the fourth. s, w: along the down tube from the bottom bracket and across it; ts, tw: the same for the top tube."""
    f = Front.get(); q = np.c_[ink.x, ink.y]; R = {n: f.tube(n, q) for n in ('dt', 'tt', 'st')}; side = np.where(ink.z >= 0, 1.0, -1.0); L = f.t['dt'].L; s, w = L - R['dt'][0], R['dt'][1]; ts, tw = f.t['tt'].L - R['tt'][0], R['tt'][1]; near = {n: np.abs(R[n][1]) - R[n][4] + np.maximum(R[n][2], 0) for n in R}
    istt = (near['tt'] < near['dt']) & (near['tt'] < near['st']); on = lambda k, d: np.where(k, d, 1.0); M = ink.M; M[:] = 0; M[:, 0] = np.round(fade(q) * 255) / 255
    h = .0545; P, W = word('FİŞEK', h, gap=.165, sx=1.20); c = .352; u = np.where(side > 0, s - (c - W / 2), (c + W / 2) - s); ink.put(3, on(np.abs(w) < .041, ink.poly(u, w + .0312, P)))      # on both sides, never mirrored
    a = 'KARBON'; b = FK.strokes(a, .0078)[1]; ink.text(3, np.where(side > 0, ts - .392, .392 + b - ts), tw - .0036, a, .0078, .22, istt & (np.abs(tw) < .0125), slant=.16)
    r = q - S0; t, hw = r @ SU, r @ SF; k = (hw > 0) & (np.abs(t - .640) < .05); g = lambda ps: [np.array(p) * .044 for p in ps]; ink.put(3, on(k, ink.poly(ink.z, t - .620, g(ROCKET + FLAME)))); ink.put(0, on(k, np.hypot(ink.z, t - .6480) - .0036))      # head tube: the rocket


def painted():
    """The front with its place on the picture, the decals of the rear, and the picture: {node: Geo}, mask."""
    key = hashlib.sha1((footprint(design) + footprint(painted_) + inspect.getsource(Front) + repr((D_ROWS, T_ROWS, S_ROWS, G_ROWS, HT_ROWS, SS_ROWS))).encode()).hexdigest()[:16]; path = os.path.join(B.CACHE, f'c_paint_{key}.npz')
    if not os.path.exists(path): t = B.time.time(); d, m = painted_(); os.makedirs(B.CACHE, exist_ok=True); np.savez_compressed(path + '.tmp.npz', m=np.round(m * 255).astype(np.uint8), **{f'{n}_{k}': getattr(g, k) for n, g in d.items() for k in ('V', 'F', 'N', 'UV')}); os.replace(path + '.tmp.npz', path); log(f'  paint in {B.time.time() - t:.1f}s')
    with np.load(path) as z: return {n: Geo(*(z[f'{n}_{k}'] for k in ('V', 'F', 'N', 'UV'))) for n in dict.fromkeys(k.split('_')[0] for k in z.files if '_' in k)}, z['m'].astype(np.float32) / 255


LEAN = math.tan(math.radians(5.2))


def lean(g):
    """The varnish of the flat sides mirrors the floor and not the windows of a room: their shading normals look down a little, so the colour stays deep and only the edges draw a line of light."""
    n = g.N.copy(); n[..., 1] -= LEAN * np.abs(n[..., 2]); return Geo(g.V, g.F, unit(n), g.UV)


def painted_(size=2048):
    f = Front.get(); c = FK.Canvas(size); lines = {n: (f.t[n].c(f.t[n].L), f.t[n].c(0)) for n in ('dt', 'tt', 'st')}
    for g, uv, k in f.mesh():
        for s in (1, -1):
            q = g if s > 0 else g.mirror_z(); w = uv if s > 0 else uv[:, ::-1]
            if k == 'side': c.side('Frame', lean(q), lines, 'side'); continue
            m = np.floor(w[..., 0].min(1) / .46).astype(int)
            for i in np.unique(m): j = m == i; c.add('Frame', Geo(q.V, q.F[j], q.N[j]), w[j], 'rim', .9)
    return c.finish(design)


# ======================================================================================================================
# Aluminium: lofted tubes, welds, milled forgings
# ======================================================================================================================
def rrect(h, b, r, c=0.0, m=2):
    """Rounded rectangle with slightly crowned faces: points and normals (n, 2) as (up, side), one turn from the middle of the top."""
    r = min(r, h * .98, b * .98); P_, N = [], []
    for q in range(4):
        a0 = q * math.pi / 2; d, e = np.array([math.cos(a0), math.sin(a0)]), np.array([-math.sin(a0), math.cos(a0)]); H, W = (h, b) if q % 2 == 0 else (b, h); l = W - r
        P_.append(d * (H + c)); N.append(d); o = d * (H - r) + e * l; tilt = math.atan2(2 * c, l)
        for i in range(m + 1): a = a0 + tilt + (math.pi / 2 - 2 * tilt) * i / m; v = np.array([math.cos(a), math.sin(a)]); P_.append(o + v * r); N.append(v)
    return np.array(P_), np.array(N)


class Loft:
    """Tube with rounded square sections; rows x, y, z, half height, half width, corner radius. lat: the direction the width points to."""
    def __init__(s, rows, n=4, crown=.0004, m=2, lat=(0, 0, 1.0)):
        R = np.array(rows, float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[:, :3], axis=0), axis=1))]; s.c = CubicSpline(t, R[:, :3], bc_type='natural'); s.v = CubicSpline(t, R[:, 3:6], bc_type='natural'); s.L = t[-1]; s.crown, s.m, s.lat = crown, m, np.array(lat, float)
        s.u = np.concatenate([np.linspace(a, b, n, endpoint=False) for a, b in zip(t[:-1], t[1:])] + [[t[-1]]])
    def frame(s, u):
        u = np.atleast_1d(u); T = unit(s.c(u, 1)); b = unit(s.lat - T * (T @ s.lat)[:, None]); up = np.cross(b, T); return s.c(u), T, up * np.where(up[:, 1:2] < 0, -1, 1), b
    def ring(s, u, grow=0.0):
        """Points and normals of the section at u, grown by some thickness."""
        X, T, up, b = s.frame(u); P_, N = [], []
        for x, a, c, (h, w, r) in zip(X, up, b, s.v(np.atleast_1d(u))): p, n = rrect(h + grow, w + grow, r + grow, s.crown, s.m); P_.append(x + p[:, :1] * a + p[:, 1:] * c); N.append(n[:, :1] * a + n[:, 1:] * c)
        return np.array(P_), np.array(N)
    def geo(s, caps=(False, False), u=None, grow=0.0):
        """Mesh with brushed surface: u runs along the tube, v around it."""
        u = s.u if u is None else np.asarray(u); P_, N0 = s.ring(u, grow); e = 1e-4; d = unit((s.ring(np.minimum(u + e, s.L), grow)[0] - s.ring(np.maximum(u - e, 0), grow)[0])); N = unit(N0 - d * (N0 * d).sum(-1, keepdims=True)); n, m = P_.shape[:2]; w = np.arange(m + 1) % m; P_, N = P_[:, w], N[:, w]; m += 1; v = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P_[n // 2], axis=0), axis=1))]; UV = np.stack(np.meshgrid(u, v, indexing='ij'), -1).reshape(-1, 2)
        I, J = [q.ravel() for q in np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing='ij')]; f = lambda i, j: i * m + j; a, b, c, d_ = f(I, J), f(I + 1, J), f(I + 1, J + 1), f(I, J + 1); F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d_], 1)]); V, NN = P_.reshape(-1, 3), N.reshape(-1, 3); g = facing(V, F, NN); g = [brush(g, uv=UV[g.F])]; T = s.frame(u)[1]
        for i, on, sg in ((0, caps[0], -1), (-1, caps[1], 1)):
            if on: V2 = np.vstack([P_[i, :-1], P_[i, :-1].mean(0)]); k = len(V2) - 1; F2 = np.array([(j, (j + 1) % k, k) for j in range(k)]); g.append(brush(facing(V2, F2, np.tile(T[i] * sg, (k + 1, 1)))))
        return cat(g)


def facing(V, F, N):
    """Triangles with the winding their vertex normals ask for."""
    fn, ar = face_normals(V, F); fl = (fn * N[F].mean(1)).sum(1) < 0; F = F.copy(); F[fl] = F[fl][:, ::-1]; F = F[ar > 1e-13]; return Geo(V, F, N[F])


BR = .1600, .0800                                     # the picture 'brush' in metres: twice a pattern of 80 x 40 mm that repeats
BL = .0800, .0800                                     # 'blast': twice 40 x 40 mm


def brush(g, d=(1.0, 0.0), uv=None, art='brush'):
    """Raw aluminium: streaks run along d in the side view. uv: metres along and across, if known."""
    R_ = BR if art == 'brush' else BL
    X = g.V[g.F]; n, _ = face_normals(g.V, g.F); d = unit(np.array(d, float)); e = np.array([-d[1], d[0]])
    if uv is None: al, ac = X[..., :2] @ d, X[..., :2] @ e; k = (np.abs(n[:, 2]) > .6)[:, None]; uv = np.stack([np.where(k | (np.abs(n[:, :2] @ d) < .7)[:, None], al, ac), np.where(k, ac, X[..., 2])], -1)
    q = np.array(R_) / 2; uv = uv - np.floor(uv.min(1, keepdims=True) / q) * q; g.UV = B.atlas_uv(art, *np.moveaxis(np.clip(uv / np.array(R_), 0, 1), -1, 0)); return g if g.C is not None else g.tint(ALU_ if art == 'brush' else FORGED)


def bead(P_, N, a, b=None, w=.0038, h=.0013, pitch=.0038, seg=3):
    """Stacked weld along the closed curve P_ (n, 3): N outward normal of the tube, a direction along it away from the joint, b along the other part. One strip per scale, its ripple is in the normals."""
    b = -a if b is None else b; Q_ = np.vstack([P_, P_[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q_, axis=0), axis=1))]; n = max(8, int(round(s[-1] / pitch))); u = np.linspace(0, s[-1], n, endpoint=False); ip = lambda X: np.stack([np.interp(u, s, np.vstack([X, X[:1]])[:, i]) for i in range(3)], 1)
    P_, N, a, b = ip(P_), unit(ip(N)), unit(ip(np.broadcast_to(a, P_.shape))), unit(ip(np.broadcast_to(b, P_.shape))); T = unit(np.roll(P_, -1, 0) - np.roll(P_, 1, 0)); X, M_ = [], []
    for j in range(seg + 1): q = j / seg; f = 4 * q * (1 - q); X.append(P_ + a * w * (1 - q) + b * w * q + N * (h * f - .0003) + T * .0011 * f); M_.append(unit(N + (a * (1 - 2 * q) + b * (2 * q - 1)) * .9))
    X, M_ = np.stack(X, 1), np.stack(M_, 1); F, NN = [], []; k = .75
    for i in range(n):
        i1 = (i + 1) % n
        for j in range(seg):
            w0, w1 = (.3 + .7 * 4 * q * (1 - q) for q in (j / seg, (j + 1) / seg)); c = [i * (seg + 1) + j, i1 * (seg + 1) + j, i1 * (seg + 1) + j + 1, i * (seg + 1) + j + 1]; v = [unit(M_[i, j] - T[i] * k * w0), unit(M_[i1, j] + T[i1] * k * w0), unit(M_[i1, j + 1] + T[i1] * k * w1), unit(M_[i, j + 1] - T[i] * k * w1)]; F += [(c[0], c[1], c[2]), (c[0], c[2], c[3])]; NN += [(v[0], v[1], v[2]), (v[0], v[2], v[3])]
    V, F, NN = X.reshape(-1, 3), np.array(F), np.array(NN); fn, _ = face_normals(V, F); fl = (fn * M_.reshape(-1, 3)[F].mean(1)).sum(1) < 0; F[fl] = F[fl][:, ::-1]; NN[fl] = NN[fl][:, ::-1]; C = np.tile(np.array(bkit.lin('#d9dadb')), (n, seg + 1, 1)); C[:, [0, -1]] *= .50; return Geo(V, F, NN, None, C.reshape(-1, 3))


def seam(l, u, sg=1, **k):
    """Bead round a loft at u."""
    P_, N = l.ring(u); T = l.frame(u)[1][0] * sg; return bead(P_[0], N[0], T, **k)


def half(p, e): p, e = np.asarray(p, float), np.asarray(e, float); return lambda x, y: (x - p[0]) * e[0] + (y - p[1]) * e[1]      # the plane through p with its outside towards e
def less(f, *g): return lambda x, y: np.maximum.reduce([f(x, y)] + [-q(x, y) for q in g])
def also(f, *g): return lambda x, y: np.maximum.reduce([f(x, y)] + [q(x, y) for q in g])
def part(f, z0, z1, cham=.0012, d=(1.0, 0.0), **k): return brush(FK.milled(FK.blob([f], tol=k.pop('tol', .00042)), z0, z1, cham, **k), d, art='blast')
def boss(p, r, z0, z1, c=.0007, n=24): return brush(lathe([(r - c, z0), (r, z0 + c), (r, z1 - c), (r - c, z1), (0, z1)], n, (*p, 0), angle=30), art='blast')


ALU_, FORGED = '#d3d7dc', '#b9bec5'                   # polished tubes, plates with a satin skin
CS, SS = Loft(CS_ROWS, 1), Loft(SS_ROWS, 2)
P_AT = lambda rows, i: (np.array(rows[i][:2]), rows[i][2])


@cached
def g_arm():
    """Right arm of the chain stay at the main pivot: milled, with a pocket."""
    p, _ = P_AT(CS_ROWS, 0); e = unit(p - L1); f = also(U2(circ2(L1, .0176), (cap2(L1 + e * .010, p + e * .012, .0158, .0166), .012)), half(p + e * .0010, e)); w = cap2(L1 + e * .0290, L1 + e * .0445, .0072, .0082)
    return cat([part(f, ARM_Z[0], ARM_Z[1], .0014, e, pockets=[(FK.blob([w], tol=.00024), .0030)], holes=[]), boss(L1, .0156, .0308, ARM_Z[0] + .001)])


@cached
def g_yoke():
    """Bridge between the arms, in front of the tyre."""
    p, _ = P_AT(CS_ROWS, 0); th = math.atan2(L1[1] - A[1], L1[0] - A[0]) - .035; c = A + .3900 * np.array([math.cos(th), math.sin(th)]); r = np.array([math.cos(th), math.sin(th), 0]); z = ARM_Z[0] + .0006; l = Loft([(*c, -z, .0140, .0078, .0036), (*(c + r[:2] * .0006), -z * .5, .0122, .0066, .0034), (*(c + r[:2] * .0010), 0, .0116, .0060, .0032), (*(c + r[:2] * .0006), z * .5, .0122, .0066, .0034), (*c, z, .0140, .0078, .0036)], 1, lat=r)
    return cat([l.geo(), seam(l, .0024, seg=2), seam(l, l.L - .0024, -1, seg=2)])


@cached
def g_fork():
    """Forked end of the chain stay round the tongue of the dropout (right side): two ears on a block."""
    p, z = P_AT(CS_ROWS, -1); e = unit(L2 - p); o = also(U2(circ2(L2, .0146), (cap2(L2, p - e * .012, .0146, .0150), 0)), half(p - e * .0010, -e)); block = less(o, circ2(L2, .0172)); g = [part(block, HL_Z[0] - .0064, HL_Z[1] + .0064, .0012, e)]
    ear = also(U2(circ2(L2, .0146), (cap2(L2, p, .0146, .0150), 0)), half(L2 - e * .0215, -e)); return cat(g + [part(ear, a, b, .0011, e) for a, b in ((HL_Z[0] - .0064, HL_Z[0] - .0008), (HL_Z[1] + .0008, HL_Z[1] + .0064))])


def g_chain_stays(): r = cat([CS.geo(), g_arm(), g_fork(), seam(CS, .0030), seam(CS, CS.L - .0032, -1, seg=2)]); return cat([g_yoke(), r, r.mirror_z()])


DROP_Z = B.DROP_Z


@cached
def g_drop():
    """Dropout, right side: axle seat, tongue of the Horst link, socket for the seat stay."""
    p, z = P_AT(SS_ROWS, -1); e, q = unit(p - A), unit(L2 - A); f = U2(circ2(A, .0222), (cap2(A, L2, .0168, .0156), .024), (cap2(A, p + e * .01, .0172, .0132), .024)); main = less(also(f, half(p, e)), circ2(L2, .0176)); m = unit(e + q); pk = lambda a, b, r0, r1: FK.blob([cap2(a, b, r0, r1)], tol=.00024)
    g = [part(main, .0790, DROP_Z, .0014, e, tol=.00042, pockets=[(circle(.0136, 22, A), .0014), (pk(A + e * .0270, A + e * .0470, .0088, .0068), .0032), (pk(A + q * .0268, A + q * .0372, .0085, .0076), .0032)])]
    tongue = also(U2(circ2(L2, .0152), (cap2(L2, A, .0152, .0160), 0)), half(L2 - q * .0290, -q)); return cat(g + [part(tongue, HL_Z[0], HL_Z[1], .0010, q)])


CAL = lambda x, y: tuple((B.CAL_R[0] @ np.array([x, y, 0]) + B.CAL_R[1])[:2])      # side view of the rear caliper: along the disc, away from the axle


@cached
def g_brake_mount():
    """Post mount on the left: a milled arch from the seat stay to the rear post and a strut down to the dropout; its foot is welded to the stay."""
    a, b = CAL(.0365, -.0215), CAL(-.0365, -.0215); up = np.array(CAL(0, 1.0)) - CAL(0, 0); ax = np.array(CAL(1.0, 0)) - CAL(0, 0); z0, z1 = -.0842, -.0772; u = float(np.interp(-a[0], -SS.c(SS.u)[:, 0], SS.u)); X, T, U_, _ = (q[0] for q in SS.frame(u)); T, n = T[:2], U_[:2]; o = X[:2] + n * float(SS.v(u)[0]); foot = half(o - n * .0030, -n)
    f = U2(cap2(CAL(-.0365, -.0125), b, .0086, .0086), (cap2(b, CAL(0, -.0270), .0080, .0058), .010), (cap2(CAL(0, -.0270), a, .0058, .0080), .010), (cap2(a, CAL(.0365, -.0125), .0086, .0086), .008), (cap2(CAL(-.0330, -.0300), A + (.004, .018), .0078, .0100), .012)); f = also(f, half(CAL(0, -.0040), up), lambda x, y: np.where(x > -.405, foot(x, y), -1.0))
    g = part(f, z0, z1, .0012, ax); R3 = np.stack([[*ax, 0], [*up, 0], [0, 0, 1]], 1); t = np.linspace(-.04, .04, 400); q = o + np.outer(t, T); t = t[(f(q[:, 0], q[:, 1]) < 0) & (q[:, 0] > -.405)]; c = o + T * (t[0] + t[-1]) / 2; P_, N = rrect((t[-1] - t[0]) / 2, (z1 - z0) / 2, .0024); k = lambda P_, c=(0, 0, 0): np.c_[P_[:, :1] * T, P_[:, 1]] + np.array(c)
    return cat([g, bead(k(P_, (*c, (z0 + z1) / 2)), k(N), np.array([*n, 0]), w=.0034), *[brush(boxg((.0168, .0190, .0130), (*CAL(x, -.0131), -.0733), R3, .0012), ax, art='blast') for x in (.0365, -.0365)]])


@cached
def g_seat_eye():
    """Upper end of the seat stay: a forged eye as round as a barrel, the tube narrows into it."""
    p, z = P_AT(SS_ROWS, 0); e = unit(p - U2_); a, b = SE_Z; h, w, r = SS_ROWS[0][3:]; neck = Loft([(*(p + e * .0010), z, h, w, r), (*(U2_ + e * .0190), z - .0004, h - .0008, w + .0002, r + .0014), (*(U2_ + e * .0060), z - .0010, h - .0030, w - .0002, r + .0020)], 2, m=3)
    return cat([neck.geo(), brush(lathe([(.0112, a + .0004), (.0132, a), (.0152, a + .0012), (.0164, a + .0036), (.0167, a + .0060), (.0167, b - .0060), (.0164, b - .0036), (.0152, b - .0012), (.0132, b), (.0112, b - .0004)], 26, (*U2_, 0), angle=50), art='blast')])


def g_seat_stays(): r = cat([SS.geo(), g_drop(), g_seat_eye(), seam(SS, .0030), seam(SS, SS.L - .0030, -1)]); return cat([r, r.mirror_z(), g_brake_mount()])


# ======================================================================================================================
# Rocker, pivots, shock and its mount
# ======================================================================================================================
@cached
def g_rocker():
    """Machined rocker, one plate on either side: pockets with a window in their floor, a rib towards the middle, raised seats for the bearings. At the seat stay it is a fork: a second cheek on the outside, tied to the plate in front of the eye, holds the eye between them."""
    o = U2(poly2([U1, U2_, K]), (circ2(U1, .0168), .014), (circ2(U2_, .0156), .014), (circ2(K, .0152), .014)); m = (U2_ + K) / 2; e = lambda x, y, d: np.minimum.reduce([circ2(U1, .0178 + d)(x, y), circ2(U2_, .0372 + d)(x, y), circ2(K, .0162 + d)(x, y)])
    w = lambda s, d: (lambda x, y: smax3(smax3(smax3(o(x, y) + .0062 + d, .0040 + d - np.abs((x - U1[0]) * (m - U1)[1] - (y - U1[1]) * (m - U1)[0]) / np.linalg.norm(m - U1), .008), -e(x, y, d), .008), s * ((x - U1[0]) * (m - U1)[1] - (y - U1[1]) * (m - U1)[0]), .0005))
    z0, z1 = RK_Z; zi, zo, c = z0 + .0010, z1 - .0010, .0013; zm = zo - .0040; bl = lambda f: FK.ccw(FK.blob([f], tol=.00062)); out = FK.ccw(FK.blob([o], tol=.00052)); I = FK.inset(out, c); P_, W = [bl(w(k, 0)) for k in (1, -1)], [bl(w(k, .0040)) for k in (1, -1)]; H = [FK.inset(p, -.0007) for p in P_]
    g = [FK.wall(out, zi, out, zo - c), FK.wall(out, zo - c, I, zo), FK.flat([I, *H], zo, 1), FK.flat([out, *W], zi, -1)]
    for p, h, q in zip(P_, H, W): g += [FK.wall(p, zm, p, zo - .0007, inward=True), FK.wall(p, zo - .0007, h, zo, inward=True), FK.flat([p, q], zm, 1), FK.wall(q, zi, q, zm, inward=True)]
    d = unit((U1 + K) / 2 - U2_); arm = U2(circ2(U2_, .0140), (cap2(U2_, U2_ + d * .0265, .0136, .0094), .004)); fork = [FK.milled(FK.blob([arm], tol=.00042), *CK_Z, .0013), FK.milled(FK.blob([less(U2(circ2(U2_, .0136), (cap2(U2_, U2_ + d * .0265, .0132, .0090), .004)), circ2(U2_, .0189))], tol=.00042), z1 - .0024, CK_Z[0] + .0012, .0006)]
    return pair(cat(g + fork + [lathe(([(r * .80, z0)] if p is U2_ else []) + [(r, z0), (r, z1 - .0007), (r - .0007, z1), (r * .84, z1)], 18, (*p, 0), angle=30) for p, r in ((U1, .0148), (U2_, .0136), (K, .0132))]))


def bearing(p, r, z):
    """The inner side of a pivot: race, seal and the end of the bolt, seen from the middle of the bike."""
    k = lambda pts, c, n=16: lathe(pts[::-1], n, (*p, 0), angle=30).tint(c); return cat([k([(r * .82, z + .0003), (r * .68, z + .0002)], '#b9bcc1'), k([(r * .68, z + .0005), (r * .44, z + .0005)], '#1a1b1d'), k([(r * .44, z + .0005), (r * .44, z - .0004), (r * .22, z - .0004), (r * .22, z + .0006), (0, z + .0006)], '#8d9096', 8)])


def pivot(p, z, r, tint='#c9ccd1', capt=None):
    """Collet pivot, seen from the right: collar, dished cap, hexagon."""
    c = lathe([(r, z - .0004), (r, z + .0012), (r - .0010, z + .0022), (r * .75, z + .0022), (r * .70, z + .0008)], 16, (*p, 0), angle=30).tint(capt or '#26272a'); return cat([c, bolt((*p, z + .0006), (0, 0, 1), r * .69, .0018, segs=10, tint=tint)])


def g_link_metal(): return pair(cat([pivot(L1, ARM_Z[1] - .0004, .0126), pivot(L2, HL_Z[1] + .0060, .0104)]))
def cap(p, z, r):
    """Cap of a bearing, seen from the right: it stands 3 mm proud, with a dished face and a bright bolt."""
    return cat([lathe([(r, z - .0004), (r, z + .0018), (r - .0012, z + .0032), (r * .74, z + .0032), (r * .68, z + .0016)], 18, (*p, 0), angle=30).tint('#26272a'), bolt((*p, z + .0014), (0, 0, 1), r * .66, .0026, segs=12, tint='#d3d6da')])


def g_rocker_metal(): return pair(cat([cap(U2_, CK_Z[1], .0116), pivot(U1, RK_Z[1] - .0002, .0124), pivot(K, RK_Z[1] - .0002, .0108), bearing(U2_, .0136, RK_Z[0]), lathe([(.0092, .0116), (.0106, .0242)], 14, (*K, 0), angle=30).tint('#3a3c41')]))
def g_arm_metal(): return pair(cat([lathe([(.0112, z0 - .0002), (.0126, z0), (.0126, z1), (.0112, z1 + .0002)], 20, (*U2_, 0), angle=30).tint('#d3d6da') for z0, z1 in ((RK_Z[1] - .0004, SE_Z[0] + .0006), (SE_Z[1] - .0006, CK_Z[0] + .0004))]))      # the bright races between eye and rocker


@cached
def g_mount():
    """Front mount of the shock: a saddle that hugs the down tube and two milled cheeks."""
    f = Front.get(); foot = float((M - DT_AT(M)) @ FOOT) - f.half_up(M); q = lambda u, w: M + ALONG * u - FOOT * w; o = also(U2(circ2(M, .0128), (poly2(round_poly([q(-.0100, .002), q(-.0290, foot - .0030), q(-.0290, foot + .0040), q(.0290, foot + .0040), q(.0290, foot - .0030), q(.0100, .002)], .003, 3)), .008)), half(q(0, foot + .0012), -FOOT))
    ch = [part(o, .0134, .0196, .0012, ALONG)]
    s = f.strip(1, *f.span(1, M - FOOT * foot - ALONG * .0340, M - FOOT * foot + ALONG * .0340), th=.0034, to=3.45, step=.012); b = [bolt((*(q(u, foot - .0032)), 0), (*FOOT, 0), .0056, .0040, segs=12) for u in (-.0262, .0262)]; return cat([*(c for g in ch for c in (g, g.mirror_z())), brush(s, ALONG, art='blast'), *[brush(x) for x in b]])


class Kargi(FK.Shock):
    """The coil-over of the kit, its body made shorter for 75 mm of stroke on 224 mm."""
    END = .1040
    def body(s):
        cx, c0, c1 = s.can; h, e = s.hd, s.END; t = [(.0166, h - .001)]
        for i in range(3): z = h + .0014 + i * .0026; t += [(.0174, z), (.0166, z + .0013)]
        return cat([lathe(t + [(.0171, s.s0 + .001), (.0171, e - .0050), (.0178, e - .0042), (.0178, e - .0010), (.0168, e), (.0075, e)], 18, angle=30), lathe([(.0190, c0 + .0335), (.0196, c0 + .0345), (.0196, c1 - .0022), (.0182, c1), (0, c1)], 22, (cx, 0, 0), angle=30)])
    def shaft(s): return lathe([(.0070, s.END - .012), (.0070, s.L - .016)], 14)


SHOCK = Kargi(float(np.linalg.norm(K - M)), top=(.0126, .0130), low=(.0117, .0126), can=(.0462, -.0150, .0960))


# ======================================================================================================================
# Frame hardware
# ======================================================================================================================
def g_frame_metal(): return pair(bolt((*M, .0194), (0, 0, 1), .0078, .0030, segs=14, tint='#c9ccd1'))


def g_inserts():
    """Turned aluminium in the carbon: shell of the bottom bracket, bearing seats of the pivots."""
    r = lambda p, a, z0, z1: lathe([(a * .62, z0), (a, z0), (a, z1 - .0006), (a - .0008, z1), (a * .72, z1)], 16, (*p, 0), angle=30); return pair(cat([brush(r((0, 0), .0262, .0362, .0402)), brush(r(L1, .0164, .0266, .0306)), brush(r(U1, .0152, .0080, .0238))]))      # the one on the round seat tube reaches far into it


def _back(): n = np.array([MD[1], -MD[0]]); return n if n[0] < 0 else -n                               # backwards, square to the post


def g_collar_bolt(): p = MT + MD * .0050 - _back() * .0240; return bolt((*p, .0072), (0, 0, 1), .0036, .0026, segs=9)


def g_frame_accent():
    """Seat clamp and headset cups."""
    n = _back(); col = lathe([(.0184, -.0030), (.0200, -.0026), (.0206, -.0016), (.0206, .0092), (.0198, .0102), (.0158, .0102)], 24, (*MT, 0), (*MD, 0), angle=30); R3 = np.stack([[*n, 0], [*MD, 0], [0, 0, 1]], 1); ears = [boxg((.0105, .0098, .0058), (*(MT + MD * .0050 - n * .0232), s * .0043), R3, .0010) for s in (1, -1)]
    lo = [(.0296, B.T_HT0 + .0036), (.0314, B.T_HT0 + .0028), (.0314, B.T_HT0 - .0004), (.0302, B.T_HT0 - .0016), (.0230, B.T_HT0 - .0016)]; hi = [(.0276, B.T_HT1 - .0036), (.0292, B.T_HT1 - .0028), (.0292, B.T_HT1 + .0016), (.0272, B.T_HT1 + .0040), (.0170, B.T_HT1 + .0040)]
    return cat([col, *ears, *[lathe(r, 22, (*S0, 0), (*SU, 0), angle=30) for r in (lo, hi)]])


@cached
def g_head_floor():
    """Closes the head from below: the skin ends there in one level round the cup, and beside the crown one could look into it."""
    X = np.concatenate([g.V[g.F].reshape(-1, 3) for g, _, _ in Front.get().mesh()]); X = np.concatenate([X, X * [1, 1, -1]]); u, i = np.unique(np.round(X / 2e-5).astype(np.int64), axis=0, return_inverse=True); P_ = u * 2e-5; E = {}
    for t in i.reshape(-1, 3).tolist():
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if a != b: E[min(a, b), max(a, b)] = E.get((min(a, b), max(a, b)), 0) + 1
    r = P_[:, :2] - S0; near = (np.abs(r @ SU - B.T_HT0) < .025) & (np.linalg.norm(r - SU * B.T_HT0, axis=1) < .060); L = np.array([e for e, k in E.items() if k % 2 and near[e[0]] and near[e[1]]]); c = np.r_[S0 + SU * (B.T_HT0 + .0004), 0]
    V = np.stack([P_[L[:, 0]], P_[L[:, 1]], np.tile(c, (len(L), 1))], 1); n, a = face_normals(V.reshape(-1, 3), np.arange(3 * len(L)).reshape(-1, 3)); f = n @ np.r_[-SU, 0] < 0; V[f] = V[f][:, ::-1]; return Geo(V.reshape(-1, 3), np.arange(3 * len(L)).reshape(-1, 3), np.tile(np.r_[-SU, 0], (len(L), 3, 1)))


def g_frame_black():
    """Cups of the bottom bracket, seat post, the floor of the head."""
    cups = pair(lathe([(.0236, .0396), (.0244, .0404), (.0244, .0438), (.0214, .0478), (.0150, .0480)], 20)); L = float(np.linalg.norm(CL - MT)); return cat([cups, g_head_floor(), lathe([(.0155, -.002), (.0155, L - .017), (.0140, L - .012)], 18, (*MT, 0), (*MD, 0))])


@cached
def g_ports():
    """Oval ports of the cables: a rubber plug in a raised rim."""
    f = Front.get(); out = []
    for h, (x, y) in PORTS.items(): p, n = f.hit(x, y); k = unit((B.hose_bend(h, p) - p) * [1, 1, 0]); k = unit(k - n * (k @ n)); b = np.cross(n, k); R3 = np.stack([k, b, n], 1); g = lathe([(1.0, -.0030), (1.0, .0004), (.86, .0015), (.70, .0015), (.54, .0004), (0, .0008)], 11, angle=40); g.xf(np.diag([.0105, .0062, 1.0])); g.xf(R3, p); out.append(g)
    return cat(out)


def crown(x): X, _, U_, _ = (q[0] for q in SS.frame(np.interp(-x, -SS.c(SS.u)[:, 0], SS.u))); return (X + U_ * float(SS.v(np.interp(-x, -SS.c(SS.u)[:, 0], SS.u))[0])) * [1, 1, -1], U_ * [1, 1, -1]      # middle of the upper edge of the left seat stay, direction out of it


def g_swing_lines():
    """Rear brake hose and shift cable: they run inside the stays and come out through grommets."""
    s0 = SS.c(SS.L - .030); a = np.array([s0[0], s0[1], 0]) + [0, 0, s0[2] + float(SS.v(SS.L - .030)[1])]
    sh = catm([a - [0, 0, .003], a + [-.006, -.004, .0045], a + [-.024, -.010, .0080], (-.4300, .0560, .1010), (-.4640, .0370, .1022), (-.4828, .0090, .1008), *B.shift_loop(a0=163, n=5)], 2)
    return cat([sweep(sh, .0024, 6, angle=100).tint('#18191b'), lathe([(.0056, -.001), (.0056, .0010), (.0042, .0024), (.0028, .0028)], 14, a, unit(np.array([-.8, -.5, 1.0])), angle=40).tint('#1f2022'), B.rear_line(20, crown, -.3140, -.2960, -.2680)])


HOSE = np.array([-.0298, .0220, -.0180]), np.array([(-.0510, .0262, -.0250), (-.0705, .0350, -.0360), (-.0840, .0500, -.0420)])      # brake hose: port behind the bottom bracket, points up to the chain stay


def g_bow(): return cat([FK.bow(lambda q: rot2(HOSE[0][:2], L1, -kin(q)['a']), *HOSE), FK.collar((-.0839, .0498, -.0419), (.43, -.90, .10))])


# ---- rubber
@cached
def g_dt_guard():
    """Moulded guard under the bottom bracket and the lower half of the down tube; it follows the rim of the carbon exactly."""
    f = Front.get(); g = f.strip(0, *f.span(0, np.array([-.0160, -.0300]), np.array([.2620, .2130])), th=.0032, to=3.35, step=.026, uv='dtg', tips=G_TIP); return g


@cached
def g_stay_guard():
    """Rubber guard on the right chain stay: top and outside, blocks across."""
    out = []; u = np.r_[.0300, .0304, .0320, np.linspace(.042, .220, 6), .2280, .2296, .2300]; k = np.r_[0, .5, .9, np.ones(6), .9, .5, 0]; P_, N = [], []
    for a, q in zip(u, k): p, n = CS.ring(a); X, T, U_, b = (z[0] for z in CS.frame(a)); d = (p[0] - X) @ np.stack([U_, b], 1); an = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); w = np.linspace(-.62, 2.62, 17); L = [np.array([np.interp(w, np.r_[an - 2 * math.pi, an, an + 2 * math.pi], np.tile(z[:, i], 3)) for i in range(3)]).T for z in (p[0], n[0])]; e = np.minimum(1, np.minimum(np.arange(17), np.arange(17)[::-1]) / 1.0); th = .0030 * e * q - .0003; P_.append(L[0] + unit(L[1]) * th[:, None]); N.append(unit(L[1]))
    g = B.grid(np.array(P_), angle=34); q = cKDTree(np.reshape(P_, (-1, 3))).query(g.V)[1][g.F]; g.UV = B.atlas_uv('stay', (u[q // 17] - u[0]) / (u[-1] - u[0]), (q % 17) / 16); m = g.V[g.F].mean(1); n, _ = face_normals(g.V, g.F); c = CS.c(np.interp(-m[:, 0], -CS.c(CS.u)[:, 0], CS.u))
    if ((m - c) * n).sum() < 0: g.F, g.N, g.UV = g.F[:, ::-1].copy(), -g.N[:, ::-1], g.UV[:, ::-1]
    return g


# ======================================================================================================================
# Assembly
# ======================================================================================================================
def p_frame():
    for n, g in painted()[0].items(): yield n, 'PAINT_Frame', g
    yield 'Frame', 'Brushed', cat([g_inserts(), g_mount()])
    yield 'Frame', 'Metal', g_frame_metal()
    yield 'Frame', 'Ano', g_frame_accent().tint('#1d1e21')
    yield 'Frame', 'Black', B.post_print(MT, MD, .0130)
    yield 'Frame', 'Black', cat([g_frame_black().tint(B.BLK), FK.collar(HOSE[0], (-.99, 0, -.15)).tint('#18191b')])


def p_swing():
    yield 'Swingarm', 'Brushed', g_seat_stays()
    yield 'Swingarm', 'Metal', g_arm_metal()


def p_linkage():
    yield 'Link', 'Brushed', g_chain_stays()
    yield 'Link', 'Metal', g_link_metal()
    yield 'Link', 'Black', g_bow().tint('#18191b')
    g = g_rocker(); n, _ = face_normals(g.V, g.F); k = (np.abs(n[:, 2]) > .30) & (np.abs(n[:, 2]) < .97); yield 'Rocker', 'Brushed', brush(Geo(g.V, g.F[~k], g.N[~k]), unit(K - U2_), art='blast'); yield 'Rocker', 'Metal', Geo(g.V, g.F[k], g.N[k]).tint('#d9dbdf')
    yield 'Rocker', 'Metal', g_rocker_metal()


def p_shock(): yield from SHOCK.parts(M, K)


def p_drive():
    for n, m, g in B.PARTS['drivetrain']():
        if n != 'Idler' and g.tris: yield n, m, g


def p_saddle():
    """The saddle of bike.py on the post of this frame."""
    d = (*SAD_D, 0); post = CL - np.array([-.1731, .4780])
    for n, m, g in ((*q[:2], q[2]) for q in (('Frame', 'Black', B.g_saddle()), ('Frame', 'Ano', B.g_saddle_rails().tint('#3a3b3f')))): yield n, m, g.move(d)
    yield 'Frame', 'Black', B.g_saddle_clamp().move((*post, 0)); yield 'Frame', 'Metal', g_collar_bolt()


def p_guards():
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_ports().tint('#242527')])
    yield 'Link', 'Rubber', g_stay_guard()


PARTS = {**B.PARTS, 'frame': p_frame, 'swingarm': p_swing, 'linkage': p_linkage, 'shock': p_shock, 'drivetrain': p_drive, 'saddle': p_saddle, 'guards': p_guards}


def assemble(names):
    bucket = {}
    for n in names:
        for node, mat_, g in PARTS[n]():
            if mat_ in B.FIN: g, mat_ = B.on_finish(g, mat_), 'Parts'
            bucket.setdefault((node, mat_), []).append(g)
    return {k: cat(v) for k, v in bucket.items()}


def check(bucket, steps=(0, .05, .10, .15, .20)):
    """Do parts cut into each other anywhere in the travel? Overlapping triangles away from the pivots and the air between tyre, frame and saddle, in mm."""
    from mathutils import Vector
    g = lambda *n: cat([Geo(v.V, v.F, np.zeros((len(v.F), 3, 3))) for k, v in bucket.items() if k[0] in n]); G = {'frame': g('Frame'), 'crank': g('Crank'), 'arm': g('Swingarm'), 'wheel': g('RearWheel'), 'link': g('Link'), 'rocker': g('Rocker'), 'shock': g('ShockBody'), 'shaft': g('ShockShaft')}
    pairs = [('frame', 'arm'), ('frame', 'wheel'), ('frame', 'link'), ('frame', 'rocker'), ('frame', 'shock'), ('frame', 'shaft'), ('arm', 'wheel'), ('arm', 'link'), ('arm', 'rocker'), ('arm', 'shock'), ('arm', 'shaft'), ('link', 'shock'), ('link', 'wheel'), ('link', 'shaft'), ('rocker', 'shock'), ('rocker', 'wheel'), ('crank', 'arm'), ('crank', 'link'), ('shock', 'wheel')]
    for t in steps:
        q = kin(t); mv = {'arm': (L2, q['l'], q['th']), 'wheel': (L2, q['l'], q['th']), 'link': (L1, L1, q['a']), 'rocker': (U1, U1, q['up']), 'shock': (M, M, q['sh']), 'shaft': (K, q['k'], q['sh'])}; now, tree = {}, {}
        for n, x in G.items(): o, p, a = mv.get(n, (L1, L1, 0)); now[n] = Geo(x.V.copy(), x.F).rz(a, o).move((*(p - o), 0)); tree[n] = B.bvh_of([now[n]])
        piv = np.array([L1, U1, M, q['l'], q['u'], q['k']]); out = []
        for a, b in pairs:
            i = np.array([x[0] for x in tree[a].overlap(tree[b])], int)
            if not len(i): continue
            c = now[a].V[now[a].F[np.unique(i)]].mean(1); c = c[np.linalg.norm(c[:, None, :2] - piv, axis=2).min(1) > .0215]
            if len(c): u, k = np.unique(np.round(c * 50), axis=0, return_counts=True); out.append(f'{a}/{b} {len(c)}: ' + ' '.join(f"({','.join(str(int(q * 20)) for q in p_)})x{n_}" for p_, n_ in list(zip(u, k))[:9]))
        w = now['wheel']; near = lambda n: 1000 * min(tree[n].find_nearest(Vector(v))[3] for v in w.V[(np.hypot(w.V[:, 0] - q['ax'][0], w.V[:, 1] - q['ax'][1]) > .34)][::2].tolist())
        print(f'{t * 1000:4.0f} mm: tyre to frame and saddle {near("frame"):.1f}, to seat stay {near("arm"):.1f}, to chain stay {near("link"):.1f} |', '; '.join(out) or 'nothing touches')
    for t in (.10, .15, .18, .20):                                          # fork: tyre, crown and fender against the frame
        tr = B.bvh_of([G['frame']]); f = g('ForkLower', 'FrontWheel'); f.move((*(SU * t), 0)); i = np.array([x[1] for x in tr.overlap(B.bvh_of([f]))], int); near = min(tr.find_nearest(Vector(v))[3] for v in f.V[(f.V[:, 0] < .62) & (np.abs(f.V[:, 2]) < .05)].tolist())
        print(f'{t * 1000:4.0f} mm at the fork: {near * 1000:.1f} mm to the frame,', f'{len(np.unique(i))} overlap at {np.round(f.V[f.F[np.unique(i)]].mean((0, 1)) * 1000).astype(int).tolist()}' if len(i) else 'nothing touches')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default=','.join(PARTS)); ap.add_argument('--out', default='assets/models/bike_c.glb'); ap.add_argument('--warm', type=float, default=0); ap.add_argument('--fast', action='store_true'); ap.add_argument('--kin', action='store_true'); ap.add_argument('--check', action='store_true'); ap.add_argument('--whole', action='store_true'); a = ap.parse_args()
    bkit.reset(); atlas(a.whole or a.check); adopt()
    if a.kin: return kin_table()
    if a.warm: B.DEADLINE[0] = a.warm
    for h, (x, y) in PORTS.items(): p, n = Front.get().hit(x, y); q = B.HOSES[h][3]; q[3] = p + n * .0008; q[2] = B.hose_bend(h, q[3])      # the cables end on the surface of this frame
    hoses()
    try:
        bucket = assemble(a.parts.split(',')); bucket = bucket if a.whole or a.check else B.split(bucket, False)
        if a.check: return check(bucket)
        if not a.fast: bucket = B.finish(bucket, 'c')
    except B.OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    tmp = os.path.join(B.CACHE, 'tex_c'); os.makedirs(tmp, exist_ok=True); tex = {}; f = lambda n: os.path.join(tmp, n + '.webp'); BC = 'baseColorTexture'
    if ('Frame', 'PAINT_Frame') in bucket: tex['PAINT_Frame'] = {BC: B.save_mask(painted()[1], f('PAINT_Frame'))}
    k = ('ForkLower', 'PAINT_Fork')
    if k in bucket: _, M_ = B.fork_paint([bucket[k]]); tex['PAINT_Fork'] = {BC: B.save_mask(M_, f('PAINT_Fork'))}
    if any(k[1] == 'PAINT_Rim' for k in bucket): tex['PAINT_Rim'] = {BC: B.save_mask(B.rim_mask(), f('PAINT_Rim'))}
    base, orm, nor, alpha = B.parts_images(); tex['Parts'] = tex['Rotor'] = {BC: B.save_color(base, f('Parts'), 92, alpha), 'metallicRoughnessTexture': B.save_steps(orm, f('Parts_orm'), 3), 'normalTexture': B.save_steps(nor, f('Parts_normal'), 4, 128)}
    if any(k[1] == 'Plate' for k in bucket):
        from PIL import Image
        Image.fromarray(np.round(B.plate_image() * 255).astype(np.uint8), 'RGBA').save(f('Plate'), lossless=True, quality=100, method=6, exact=True); tex['Plate'] = {BC: f('Plate')}
    for k in sorted(bucket): print('   ', k, bucket[k].tris)
    B.write_glb(a.out, bucket, tex, B.chain_instances() if 'drivetrain' in a.parts else None); FK.slim(os.path.join(B.ROOT, a.out)); print('    textures KB:', {os.path.basename(v)[:-5]: os.path.getsize(v) // 1024 for t in tex.values() for v in t.values()})


if __name__ == '__main__': main()
