"""YAMAN, the race bike with a carbon monocoque and a virtual pivot -> assets/models/bike_v.glb

    PY=python3      # 3.13 with tools/bake/requirements.txt
    $PY tools/blender/bike_v.py                      # everything; --fast, --warm, --parts and --out as in bike.py
    $PY tools/blender/bike_v.py --kin                # only the table of the rear suspension
    $PY tools/blender/bike_v.py --check              # do parts touch anywhere in the travel?

Fork, wheels, drivetrain, brakes, bar, saddle, the atlas and the writer come from bike.py, the way of modelling from frame_kit.py; adopt() hands bike.py the
pivots of this frame.

Rear suspension   A four-bar: the swingarm hangs on two short links that turn in opposite directions. The lower link L1-L2 sits right above the bottom
                  bracket, turns clockwise (seen from the right) and pushes the eye K of the shock towards M on the down tube; the upper link U1-U2 hangs on
                  the seat tube and turns the other way. kin() solves it exactly; src/render/bikeRig.js does the same from extras.rig (kind 'vpp').
Front triangle    One shell, drawn as an outline in the side view with a profile on every corner. Down tube with a crease from the head tube to the bottom
                  bracket, top tube in one straight line to a short mast, a seat tube that opens at its foot into the tunnel for the shock.
Swingarm          One piece: a gently bent sheet with stays, upright and a bridge in front of the tyre.
Livery            Drawn on the true position of every texel (design()).
"""
import os, sys, math, hashlib, inspect, argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_k, '2')
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bike as B
import bkit
import frame_kit as FK
from frame_kit import *
from bike import A, FA, S0, SU, SF, Q, mir, sculpt, union, cut, cyl, cylz, boxf, log

v2 = lambda *p: np.array(p, float)


def rot2(q, o, a): c, s = math.cos(a), math.sin(a); d = np.asarray(q) - o; return np.array([o[0] + c * d[0] - s * d[1], o[1] + s * d[0] + c * d[1]])


# ======================================================================================================================
# Pivots (side view, suspension extended)
# ======================================================================================================================
L1 = v2(-.0194, .0758)                                # lower link: on the frame
L2 = v2(-.0423, .0159)                                # lower link: on the swingarm
U1 = v2(-.0759, .2987)                                # upper link: on the seat tube
U2_ = v2(-.0342, .2336)                               # upper link: on the swingarm
_low = math.radians(-4.0)                             # the shock lies this much flatter than in the first draft; both eyes turn about L1, so the leverage stays the same
K = rot2(v2(-.0744, .1120), L1, _low)                 # lower link: eye of the shock
M = rot2(v2(.1146, .2431), L1, _low)                  # shock: on the down tube
TRAVEL = .200


def pose(a):
    """Lower link turned by a (radians, clockwise negative) -> dict of the moved points and the angles of arm, upper link and shock."""
    l, k = rot2(L2, L1, a), rot2(K, L1, a); d0, ru = np.hypot(*(U2_ - L2)), np.hypot(*(U2_ - U1)); d = U1 - l; D = np.hypot(*d); q = (D * D + d0 * d0 - ru * ru) / (2 * D); h = math.sqrt(max(d0 * d0 - q * q, 0))
    v, w = U2_ - L2, U1 - L2; s = np.sign(w[0] * v[1] - w[1] * v[0]); u = l + (q * d + s * h * np.array([-d[1], d[0]])) / D; an = lambda p: math.atan2(p[1], p[0]); wr = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    th = wr(an(u - l) - an(v)); return dict(a=a, l=l, k=k, u=u, th=th, ax=rot2(A, L2, th) + l - L2, up=wr(an(u - U1) - an(U2_ - U1)), sh=wr(an(k - M) - an(K - M)), len=float(np.hypot(*(k - M))))


def kin(rear):
    """The pose in which the rear axle has risen by `rear`."""
    lo, hi = -2.2, 0.0
    for a in np.linspace(0, -2.2, 90):                                      # the first crossing, then halving
        if pose(a)['ax'][1] - A[1] >= rear: lo = a; break
        hi = a
    for _ in range(50):
        m = (lo + hi) / 2
        if pose(m)['ax'][1] - A[1] >= rear: lo = m
        else: hi = m
    return pose((lo + hi) / 2)


def kin_table():
    t = np.linspace(0, TRAVEL, 21); r = [kin(x) for x in t]; s = np.array([q['len'] for q in r]); lr = 1 / -np.gradient(s, t)
    print(' travel  leverage  shock   axle x    arm    lower   upper  shock angle'); d = math.degrees
    for x, q, l in zip(t, r, lr): print(f"{x * 1000:6.0f}  {l:7.2f}  {q['len'] * 1000:6.1f}  {q['ax'][0] * 1000:7.1f}  {d(q['th']):6.1f}  {d(q['a']):6.1f}  {d(q['up']):6.1f}  {d(q['sh']):6.1f}")
    print(f'stroke {1000 * (s[0] - s[-1]):.1f} mm, eye to eye {1000 * s[0]:.1f} mm, chain {B.N_LINKS} links')


# ======================================================================================================================
# Lines of the front triangle (side view)
# ======================================================================================================================
HT = lambda t, w=0.: S0 + SU * t + SF * w             # head tube: t along the steering axis, w forwards
MT, CL = v2(-.1165, .3920), v2(-.1731, .4780)         # top of the mast, saddle clamp (bike.py)
MD = unit(CL - MT); MN = v2(MD[1], -MD[0])
SP = lambda s, h=0.: MT - MD * s + MN * h             # seat tube: s down from its top, h forwards of its middle
BC, BR = v2(.0035, -.0045), .0335                     # shell of the bottom bracket, seen from the side
_a = HT(.6040, -.0286) - BC; DA = math.atan2(_a[1], _a[0]) + math.asin(BR / np.hypot(*_a)); DD, DN = v2(math.cos(DA), math.sin(DA)), v2(-math.sin(DA), math.cos(DA))
DP = lambda s, e: BC + DD * s + DN * (e - BR)         # down tube: s along, e above its lower edge
TT0, TT1 = HT(.6770, -.0260), v2(-.0850, .3830); TD = unit(TT1 - TT0); TN = v2(TD[1], -TD[0])
TP = lambda s, e: TT0 + TD * s - TN * e               # top tube: s backwards, e below its upper edge
HD = unit(K - M); HN = v2(HD[1], -HD[0]); HN = HN if HN[1] > 0 else -HN     # shock: along and square to it


def cross(p, d, q, e): m = np.array([d, -e]).T; return p + d * np.linalg.solve(m, q - p)[0]


def ring(r, a=68): a = math.radians(a); return rim(r * .55, r * math.sin(a), r * (1 - math.cos(a)), rd=1)


TUN = ((.0304, -.0415, .0350), (.0352, -.0485, .0350))      # tunnel for the shock at its front and rear mouth: half width, below and above the shock's axis; behind, the lower link turns into it
TUN_A = (.0790, .1420)                                # where these mouths lie along the shock, measured from its upper eye
TUN_C = v2(.030, .175)


def tun(p):
    """Half width, middle, half height and height of the point itself in the tunnel, for points of the side view."""
    q = np.asarray(p, float).reshape(-1, 2); h, a = (q - M) @ HN, (q - M) @ HD; t = np.clip((a - TUN_A[0]) / (TUN_A[1] - TUN_A[0]), 0, 1)[:, None]; w, lo, hi = (np.array(TUN[0]) * (1 - t) + np.array(TUN[1]) * t).T; return w, (lo + hi) / 2, (hi - lo) / 2, h, a


def zopen(p):
    """Half width of the tunnel at a point of the side view: here the walls start."""
    w, c, r, h, a = tun(p); return np.where((a > TUN_A[0] - .0085) & (a < .172), w * np.clip(1 - np.clip(np.abs(h - c) / r, 0, 1) ** 4, 0, 1) ** (1 / 4), 0)


LH = TP(.05, .0465), TP(.53, .0370)                   # lower edge of the top tube
UD = DP(.17, .0705), DP(.60, .0806)                   # upper edge of the down tube
FS = SP(.06, .0245), SP(.24, .0290)                   # front edge of the seat tube
DLOW, DUP = rim(.0150, .0350, .0150, .0016, .0045, .0014), rim(.0215, .0385, .0185, .0022, .0045, .0014)


st5 = lambda t: (lambda q: q ** 3 * (q * (6 * q - 15) + 10))(np.clip(t, 0, 1))
ST_AT = .1790 + .0080 * np.arange(9)                  # rows of the mesh across the shoulder of the seat tube


def st_w(s):
    """Half width of the seat tube at its ridges, the same at front and back: flat sides below the mast, then a shoulder over the tunnel."""
    s = np.asarray(s, float); return .0186 + .0072 * st5((s - .022) / .078) + .0118 * st5((s - .1800) / .0600) + .0006 * np.clip((s - .234) / .030, 0, 1)


def st_sh(p): q = MT - np.asarray(p, float).reshape(-1, 2); return q @ MD, -(q @ MN)


def shoulder(c, hs, a, b):
    """Brings an outline along the seat tube to these widths and its samples onto the rows of the mesh. a, b: where the widths take over at the top and let go at the foot."""
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
    s_, h = st_sh(c.P); on = lambda s_, h: (np.sign(h) == hs) & (np.abs(h) < .042); k = np.flatnonzero(on(s_, h) & (s_ > ST_AT[0] - .004) & (s_ < ST_AT[-1] + .004)); i, j = k[0], k[-1]; r = slice(max(i - 2, 0), j + 3); f, g = CubicHermiteSpline(c.s[r], c.P[r], c.T[r]), PchipInterpolator(c.s[r], c.par[r])
    u = np.linspace(c.s[r][0], c.s[r][-1], 4000); v = st_sh(f(u))[0]; o = np.argsort(v); at = np.sort(np.interp(ST_AT, v[o], u[o])); c.P, c.T, c.par, c.s = (np.concatenate([q[:i], n, q[j + 1:]]) for q, n in ((c.P, f(at)), (c.T, unit(f(at, 1))), (c.par, g(at)), (c.s, at))); c.N = left(c.T)
    s_, h = st_sh(c.P); w = np.where(on(s_, h), np.minimum(st5((s_ - a[0]) / (a[1] - a[0])), 1 - st5((s_ - b[0]) / (b[1] - b[0]))) * (1 - st5((np.abs(h) - (.018 if hs > 0 else .040)) / .022)), 0); c.par[:, 1] += w * (st_w(s_) - c.par[:, 1])


def front_chains():
    ln = lambda p: (p[0], unit(p[1] - p[0])); Lu, Du, Sf = ln(LH), ln(UD), ln(FS); cF, cB, cR = cross(*Lu, *Du), cross(*Sf, *Du), cross(*Lu, *Sf); dt = lambda e: rim(.0345, .0385 - e, .0050)
    nose = Chain([(*HT(.587, .0288), 0, ring(.0288)), (*HT(.606, .0284), .012, ring(.0284)), (*HT(.636, .0256), .014, ring(.0256)), (*HT(.668, .0256), .014, ring(.0256)), (*HT(.690, .0268), 0, ring(.0268))], ds=.036, da=13)
    top = Chain([(*HT(.690, -.0268), 0, ring(.0268)), (*HT(.6770, -.0262), .0125, rim(.018, .0262, .016, rd=.8)), (*TP(.06, 0), .01, rim(.0155, .0262, .0140)), (*TP(.16, 0), .01, rim(.0146, .0243, .0126)), (*TP(.30, 0), .01, rim(.0133, .0222, .0114)), (*TP(.50, 0), .01, rim(.0120, .0208, .0105)), (*cross(TT0, TD, SP(0, .0185), MD), .018, rim(.0120, .0200, .0120, rd=.5)), (*SP(0, .0185), 0, ring(.0185))], ds=.036, da=13)
    back = Chain([(*SP(0, -.0185), 0, ring(.0185)), (*SP(.030, -.0188), .02, ring(.0188)), (*SP(.062, -.0200), .022, rim(.012, .0222, .010)), (*SP(.087, -.0350), .017, rim(.0155, .0252, .0070)), (*SP(.116, -.0355), .017, rim(.0155, .0256, .0070)), (*SP(.146, -.0238), .022, rim(.0145, .0256, .0085)), (*SP(.190, -.0236), .012, rim(.0185, .0262, .0070)),
                  (*SP(.220, -.0250), .012, rim(.0340, .0376, .0040)), (*SP(.262, -.0270), .02, rim(.0350, .0382, .0045)), (.0330, .0985, .016, rim(.0346, .0388, .0045)), (*(L1 + v2(.0207, .0185)), .0125, rim(.0346, .0392, .0028, .0010))] + arc_pts(L1, .0235, 8, -78, 2, rim(.0340, .0398, .0035)) + [(-.0195, .0420, .006, rim(.0350, .0405, .0035))] + arc_pts(BC, BR, 128, 300, 5, rim(.0355, .0410, .0035)) +
                 [(*DP(.060, 0), .03, rim(.0240, .0398, .0110)), (*DP(.16, 0), .03, DLOW), (*DP(.40, 0), .03, DLOW), (*DP(.600, 0), .03, rim(.0140, .0345, .0160)), (*HT(.6040, -.0286), .0145, rim(.018, .0275, .019, rd=.8)), (*HT(.587, -.0288), 0, ring(.0288))], ds=.036, da=13)
    hole = Chain([(*cF, .042, rim(.0122, .0288, .0150, .0014, .0040, .0014)), (*(Du[0] + Du[1] * .30), .02, DUP), (*(Du[0] + Du[1] * .10), .02, DUP), (*cB, .036, rim(.0300, .0385, .0090, .0020, .004)), (*SP(.220, .0282), .010, rim(.0326, .0376, .0045)), (*SP(.190, .0268), .012, rim(.0175, .0262, .0080)), (*SP(.130, .0252), .015, rim(.0110, .0250, .0100)), (*cR, .034, rim(.0100, .0222, .0110)), (*(Lu[0] + Lu[1] * .38), .02, rim(.0095, .0208, .0100)), (*(Lu[0] + Lu[1] * .25), .02, rim(.0100, .0223, .0106)), (*(Lu[0] + Lu[1] * .13), .02, rim(.0107, .0247, .0118))], closed=True, ds=.036, da=13)
    for c in (back, hole): c.refine(lambda m, l: (zopen(m) > 1e-5) & (l > .0135))
    shoulder(back, -1, (.034, .066), (.262, .300)); shoulder(hole, 1, (.050, .072), (.236, .262))
    return nose, top, back, hole


BANDS = [(DP(.17, .040), DP(.57, .042), .0010, .0010, 5, .042), (TP(.09, .023), TP(.49, .019), .0010, .0010, 3, .042), (SP(.104), SP(.160), .0008, .0008, 3, .0187)]
SIDES = {'dt': (DP(0, .040), DP(.62, .040)), 'tt': (TP(.02, .023), TP(.50, .019)), 'st': (SP(0), SP(.215))}


def calm(p):
    """How freely the side of the front triangle may leave its guides (Plate): much in the web and on the tubes, so that reflections run on without patches, little at head tube and seat tube, where round parts sit."""
    w, m, d = np.abs((p - S0) @ SF), np.abs((p - SP(0)) @ MN), (SP(0) - p) @ MD; return np.where((w < .032) | ((m < .030) & (d > -.02) & (d < .260)), .02, .2)


class Front:
    """The shell of the front triangle, kept because guards, ports and letters need its surface."""
    _s = None

    @classmethod
    def get(c):
        if c._s is None:
            nose, top, back, hole = front_chains(); gd = [(*HT(t), np.interp(t, [.587, .606, .636, .668, .690], [.0288, .0284, .0256, .0256, .0268])) for t in (.587, .600, .620, .650, .675, .690)] + [(*SP(s), .0186) for s in (0, .012, .030)] + [(*BC, .0413)]; rid = np.vstack([np.linspace(p, q, 9)[:-1] for c_ in (nose, top, back, hole) for r_ in (c_.P + c_.N * rim_rows(c_, zopen)[2][:, :1],) for p, q in zip(r_[:-1], r_[1:])])
            def hexa(o, ex, ey, d, n=9): X, Y = np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)); J = o + np.outer((X + .5 * (Y % 2)).ravel() * d, ex) + np.outer(Y.ravel() * d * .866, ey); return J[np.min(np.linalg.norm(J[:, None] - rid[None], axis=2), 1) > d * .46]      # points in rows, free of the ridges
            c0 = HT(.640, -.062); dots = hexa(c0, TD, TN, .0134); dots = dots[(np.linalg.norm(dots - c0, axis=1) < .095) & ((dots - BC) @ DD > .580) & ((dots - TT0) @ TD < .112) & ((dots - S0) @ SF < -.0215)]; ts = [(q - S0) @ SU for q in nose.P]; dots = np.vstack([dots, [HT(t) for t in ts if .589 < t < .688], [HT(t, -.0115) for t in ts if .598 < t < .668]]); hb, hf = (lambda s: np.interp(s, [.17, .19, .22, .26], [-.0160, -.0165, -.0205, -.0225])), (lambda s: np.interp(s, [.17, .19, .22, .26], [.0165, .0186, .0234, .0250])); dots = np.vstack([dots, [SP(s, hb(s) + (hf(s) - hb(s)) * t) for s in ST_AT for t in (.2, .4, .6, .8)]])            # head and shoulder of the seat tube
            J = hexa(SP(.062, .010), MN, MD, .0104); a_ = st_sh(J)[0]; J = J[(a_ > .012) & (a_ < .096) & ((J - TT0) @ TD > .498)]; dots = np.vstack([dots, J, [SP(s, 0) for s in (.002, .014, .027)]])      # where mast, top tube and seat tube meet
            gd += [(*SP(s, hb(s) + (hf(s) - hb(s)) * t), st_w(s) + np.interp(s, [.17, .24], [.0008, .0003]) * 4 * t * (1 - t)) for s in np.arange(.172, .2561, .006) for t in (.12, .31, .5, .69, .88)]
            c.nose, c.top, c.back, c.hole = nose, top, back, hole; c._s = Shell([('rim', nose), ('cut', [HT(.690, w) for w in (.006, -.006)]), ('rim', top), ('cut', [SP(0, w) for w in (.004, -.004)]), ('rim', back), ('cut', [HT(.587, w) for w in (-.006, .006)])], [hole], gd, BANDS, zfun=zopen, gap=.018, ang=DA, rows=(0, 2, 3, 5, 6, 7), dots=dots, kernel='cubic', smooth=calm)
        return c._s


def tunnel():
    """Lining of the tunnel, right half, stitched to the open rims."""
    s = Front.get(); out = []
    def edge(c):
        P, T = s.rows[id(c)]; z = zopen(c.P); k = z > 1e-5; k |= np.roll(k, 1) | np.roll(k, -1); X = np.c_[c.P, z][k]; h = (X[:, :2] - M) @ HN; o = np.argsort(-h); return X[o], -h[o]
    def nn(X): w, c, r, h, _ = tun(X[:, :2]); k = (h - c) / r; g = unit(np.stack([k ** 3 / r, (np.abs(X[:, 2]) / w) ** 3 / w], 1) + 1e-9); return -np.c_[g[:, :1] * HN, g[:, 1]]
    a, b = edge(Front.back), edge(Front.hole); f = lambda q: (q - q[0]) / (q[-1] - q[0]); return zipper(a[0], b[0], f(a[1]), f(b[1]), nn(a[0]), nn(b[0]))


# ======================================================================================================================
# What bike.py has to know about this frame
# ======================================================================================================================
CS_R = [(*L2, .0410, .0150, .0055, .005), (-.0800, .0130, .0428, .0185, .0075, .0062), (-.1400, .0105, .0462, .0190, .0090, .007), (-.2100, .0070, .0512, .0185, .0095, .0072), (-.3000, .0040, .0640, .0170, .0095, .0072), (-.3800, .0065, .0790, .0155, .0085, .0070), (-.4380, .0105, .0850, .0165, .0070, .0060)]
SS_ROWS = [(*U2_, .0430, .0156, .0055, .005), (-.0750, .2170, .0436, .0150, .0066, .006), (-.1300, .1920, .0450, .0140, .0074, .0062), (-.2000, .1590, .0486, .0128, .0080, .0064), (-.2750, .1205, .0585, .0122, .0080, .0064), (-.3350, .0840, .0722, .0120, .0080, .0064), (-.3850, .0480, .0815, .0125, .0075, .0060), (-.4380, .0105, .0850, .0150, .0070, .0060)]
BRG = (26.0, .3880)                                   # bridge in front of the tyre: angle from the axle, radius
ARM_Z = (.0372, .0490)                                # pivot eyes of the swingarm, from / to
SHOCK = Shock(float(np.linalg.norm(K - M)), top=(.0126, .0130), low=(.0117, .0126), can=(.0498, -.0110, .0768), dial=0)
PORTS = [(*HT(.6260, -.0560), .0, (.4740, .5650, .0640)), (*HT(.6080, -.0600), .0, (.4600, .5420, .0520))]           # x, y of the cable ports, control point before them


def chain_circles(da=0.0): return [(np.zeros(2), B.rad(B.N_RING), 1), (B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + da), math.sin(B.CAGE_A + da)]), B.rad(B.N_JOCKEY), 1), (B.DG, B.rad(B.N_JOCKEY), -1), (A, B.rad(B.N_COG), 1)]


def adopt():
    B.CS_R, B.CS_L, B.SS_ROWS = CS_R, CS_R, SS_ROWS; B.CAGE_L, B.CAGE_A, B.chain_circles = .0680, math.radians(-97), chain_circles
    B.CAGE_DA, B.N_LINKS = B.solve_cage(); B.DT_ = B.DG + B.CAGE_L * np.array([math.cos(B.CAGE_A + B.CAGE_DA), math.sin(B.CAGE_A + B.CAGE_DA)])
    D = HD; N = HN; B.U, B.M, B.SH_D, B.SH_N, B.SH_L = M, K, D, N, float(np.linalg.norm(K - M)); B.SH_B = np.array([[N[0], 0, D[0]], [N[1], 0, D[1]], [0, 1, 0.0]]); B.SPRING0, B.SPRING1 = SHOCK.s0, SHOCK.s1
    for n in ('g_idler', 'g_idler_hub', 'g_idler_disc', 'g_idler_guard', 'g_pivot_bolt'): setattr(B, n, lambda *a, **k: EMPTY())
    B.g_guide, B.g_guide_bolts, B.g_chain_guides, B.g_collar_bolt, B.g_swing_lines = g_guide, lambda: skid_bolts((45, 105, -75)), g_chain_guides, g_collar_bolt, g_swing_lines
    N_ = B.NODES; N_.pop('Idler', None); o = {'Swingarm': (*L2, 0), 'Rocker': (*U1, 0), 'Link': (*L1, 0), 'ShockBody': (*M, 0), 'ShockShaft': (*K, 0), 'JockeyT': (*B.DT_, 0)}
    for n, p in o.items(): N_[n] = (N_[n][0], p)
    N_['ShockSpring'] = ('ShockBody', (*(M + D * B.SPRING0), 0), math.atan2(-D[1], -D[0]) - math.pi / 2)
    c = B.RIG['chain']; c.pop('idler', None); f5 = lambda v: [round(float(q), 6) for q in v]
    for k in 'PTSRU': B.RIG.pop(k, None)
    B.RIG.update(kind='vpp', M=f5(M), L1=f5(L1), L2=f5(L2), U1=f5(U1), U2=f5(U2_), K=f5(K), spring=[B.SPRING0, round(B.SPRING1, 5)]); c.update(links=B.N_LINKS, cage=[B.CAGE_L, round(B.CAGE_A + B.CAGE_DA, 6)], guide=f5(B.DG))
    for h, q in (('hose0', PORTS[0]), ('hose1', PORTS[1])):                 # the inner cables end in the ports of this frame
        a, b, r, p = B.HOSES[h]; x, y = q[:2]; e = np.array([x, y, float(Front.get().W([(x, y)])[0]) + .0010]); B.HOSES[h] = (a, b, r, [p[0], p[1], B.hose_bend(h, e), e])
    B.RIG['hoses'] = [{'a': a, 'b': b, 'r': r, 'p': [[round(float(v), 5) for v in q] for q in p]} for a, b, r, p in B.HOSES.values()]
    B.CLUSTERS[0] = tuple(n for n in B.CLUSTERS[0] if n != 'Idler')


# ---- cache: like bike.cached, but it follows names through all three files
def footprint(fn, seen=None):
    seen = {} if seen is None else seen; fn = getattr(fn, '__wrapped__', fn); key = fn.__module__ + '.' + fn.__qualname__
    if key in seen: return ''
    seen[key] = 1; out = [inspect.getsource(fn)]; stack = [fn.__code__]; names = set()
    while stack: c = stack.pop(); names |= set(c.co_names); stack += [q for q in c.co_consts if inspect.iscode(q)]
    for n in sorted(names):
        v = fn.__globals__.get(n, getattr(B, n, None))
        if n in ('log', 'DEADLINE', 'CACHE', 'T0', 'NODES', 'MATS', 'PARTS', 'RIG', 'HOSES', 'B') or v is None: continue
        if inspect.isfunction(v):
            if v.__module__ in (__name__, 'bike', 'frame_kit'): out.append(footprint(v, seen))
        elif isinstance(v, (np.ndarray, list, tuple, dict, float, int, str)) and n not in seen: seen[n] = 1; out.append(n + repr(v))
    return '\n'.join(out)


def cached(fn):
    def w(*a, **k):
        key = hashlib.sha1((footprint(fn) + repr(a) + repr(sorted(k.items()))).encode()).hexdigest()[:16]; path = os.path.join(B.CACHE, f'v_{fn.__name__}_{key}.npz')
        if os.path.exists(path):
            with np.load(path) as z: return Geo(z['V'], z['F'], z['N'], z['UV'] if 'UV' in z else None, z['C'] if 'C' in z else None)
        if B.DEADLINE[0] and B.time.time() - B.T0 > B.DEADLINE[0]: raise B.OutOfTime(fn.__name__)
        t = B.time.time(); g = fn(*a, **k)
        if g.N is None: g.normals()
        os.makedirs(B.CACHE, exist_ok=True); np.savez(path + '.tmp.npz', **{n: v for n, v in dict(V=g.V, F=g.F, N=g.N, UV=g.UV, C=g.C).items() if v is not None}); os.replace(path + '.tmp.npz', path); log(f'  {fn.__name__}: {g.tris} tris in {B.time.time() - t:.1f}s'); return g
    w.__name__ = fn.__name__; w.__wrapped__ = fn; return w


# ======================================================================================================================
# Front triangle: what is not the shell
# ======================================================================================================================
def g_tower():
    """Narrow tongue between the cheeks of the lower link: the bearing seat of L1, and the lug that holds the shock on the down tube."""
    o = blob([circ2(L1, .0172), (cap2(L1, v2(.004, .012), .0165, .026), .010)], tol=.0009); t = milled(o, -.0176, .0176, .0016)
    e = blob([circ2(M, .0135), (cap2(M - DN * .021 - DD * .018, M - DN * .021 + DD * .024, .006, .006), .016), (cap2(M, M - DN * .02, .0125, .0125), .002)], tol=.0008); return cat([t, pair(milled(e, .0136, .0204, .0014))])


# ======================================================================================================================
# Swingarm: one piece; stays, uprights in front of the tyre, a bridge between them
# ======================================================================================================================
def arc(th, r): a = math.radians(th); return np.array([A[0] + r * math.cos(a), A[1] + r * math.sin(a)])


ZM = np.array([(-.500, .0850), (-.438, .0850), (-.380, .0812), (-.300, .0700), (-.215, .0528), (-.140, .0470), (-.080, .0436), (.050, .0431)]); ZH = np.array([(-.500, .0074), (-.438, .0074), (-.380, .0092), (-.300, .0105), (-.215, .0110), (-.140, .0092), (-.080, .0068), (.050, .0059)])
ZX = np.linspace(-.5, .05, 111); _sm = lambda T: np.convolve(np.pad(np.interp(ZX, *T.T), 4, mode='edge'), np.ones(9) / 9, 'valid'); ZM, ZH = np.stack([ZX, _sm(ZM)], 1), np.stack([ZX, _sm(ZH)], 1)      # middle plane and half thickness of the arm, side to side one smooth sheet
_in = .0005 * np.clip((-.405 - ZX) / .015, 0, 1); ZM[:, 1] += _in; ZH[:, 1] -= _in      # a millimetre off its inside around the axle: air for the ring that turns with the cassette
zm, zh = (lambda p: np.interp(np.asarray(p, float).reshape(-1, 2)[:, 0], *ZM.T)), (lambda p: np.interp(np.asarray(p, float).reshape(-1, 2)[:, 0], *ZH.T))
_sa, _sb = U2_, v2(-.3300, .0890); SSD = unit(_sb - _sa); SSN = v2(SSD[1], -SSD[0]); SSN = SSN if SSN[1] > 0 else -SSN
SS = lambda s, e: _sa + SSD * s + SSN * e             # seat stay: s backwards from U2, e above its middle
ARM_LINES = {'cs': (v2(-.395, .0050), v2(-.075, .0130)), 'up': (v2(-.058, .040), v2(-.055, .205)), 'ss': (SS(.32, 0), SS(.06, 0))}


def swing_chains(inner):
    """Outline and window of the arm. Both faces use the same silhouette; the outer one has a broad bevel, the inner one a small one."""
    def rp(p, nb=.0075, top=.45, bul=0.0):
        z = float(zh(p)[0]) + bul; return rim(.0040, z * .97, .0035, .0008, .0025, .0010) if inner else rim(z * top, z, nb, .0008, .0025, .0012)
    r = lambda x, y, q, **k: (x, y, q, rp((x, y), **k)); a = lambda c, rad, a0, a1, n, **k: [(*q[:3], rp(q[:2], **k)) for q in arc_pts(c, rad, a0, a1, n)]
    out = Chain(a(A, .0205, 105, 262, 4, nb=.004) + [r(-.3700, -.0118, .03), r(-.2400, -.0155, .05), r(-.1150, -.0085, .04)] + a(L2, .0160, 268, 395, 3, nb=.0045) + [r(-.0365, .0800, .035), r(-.0400, .1500, .035), r(-.0215, .2060, .018)] + a(U2_, .0155, -20, 108, 3, nb=.0045) +
                [r(*SS(.055, .0150), .03), r(*SS(.180, .0138), .05), r(*SS(.330, .0135), .035)], closed=True, ds=.052, da=16)
    win = Chain([r(*SS(.0950, -.0142), .020), r(-.0785, .1560, .018), r(-.0800, .1150, .03), r(-.0800, .0365, .022), r(-.1500, .0345, .04), r(-.2600, .0265, .04), r(-.3760, .0235, .020), r(*SS(.280, -.0132), .03), r(*SS(.150, -.0142), .04)], closed=True, ds=.052, da=16); return out, win


class Arm:
    _s = None

    @classmethod
    def get(c):
        if c._s is None:
            c._s = []
            for inner in (0, 1):
                o, w = swing_chains(inner); gd = [(*L2, float(zh(L2)[0])), (*U2_, float(zh(U2_)[0])), (*A, float(zh(A)[0]))]; bd = [] if inner else [(v2(-.345, .0050), v2(-.110, .0120), .0012, .0010, 3, .040), (SS(.275, 0), SS(.055, 0), .0008, .0008, 2, .040), (v2(-.0585, .065), v2(-.0605, .165), .0007, .0007, 2, .030)]
                c._s.append(Shell([('rim', o)], [w], gd, bd, base=zm, side=-1 if inner else 1, gap=.026 if inner else .020, rows=(0, 2, 5, 7) if inner else (0, 2, 4, 6, 7)))
        return c._s


def g_bridge():
    """Yoke between the uprights, a blade across the front of the tyre."""
    th, r = BRG; n = arc(th, 1) - A; t = v2(-n[1], n[0]); rows = [(*arc(th, r + d), z, (h, h, b, b, .005, .005, .001, .001, 0)) for z, h, b, d in ((-.0425, .0080, .0135, 0), (-.030, .0074, .0125, .0004), (0, .0068, .0118, .0010), (.030, .0074, .0125, .0004), (.0425, .0080, .0135, 0))]; return Tube(rows, 2, lat=(*t, 0), k=2).geo()


def g_eyes():
    """Raised seats of the four bearings on the outside of the arm, and the thickened ends on the axle."""
    e = lambda p, r, z0, z1: lathe([(r, z0), (r, z1 - .0008), (r - .0008, z1), (r * .72, z1)], 16, (*p, 0), angle=30); return pair(cat([e(L2, .0142, .046, ARM_Z[1]), e(U2_, .0136, .046, ARM_Z[1])]))


# ======================================================================================================================
# Links, pivots
# ======================================================================================================================
TI, EDGE = '#6a6e76', '#e4e7ea'                         # links: grey anodised, their edges cut afterwards
LK_Z, UK_Z = (.0203, .0332), (.0281, .0366)


def bearing(p, z, r, bolt_r=None, cap='#c9ccd1', shell='#8d9196', h=.0018):
    """Pivot seen from the right: ground outer ring, dark seal, bolt head with a hexagon. z: face it sits on."""
    b = bolt_r or r * .60; n_ = 16 if r > .0110 else 14; a = lathe([(r, z - .0006), (r, z + .0005), (r - .0006, z + .0011), (r * .83, z + .0011)], n_, (*p, 0), angle=30).tint(shell); s = lathe([(r * .84, z + .0006), (b * .9, z + .0004)], n_, (*p, 0)).tint('#17181a'); return cat([a, s, bolt((*p, z + .0002), (0, 0, 1), b, h, hexr=b * .52, segs=12 if r > .0110 else 10, tint=cap)])


def g_link():
    """Lower link: two milled cheeks with a pocket, joined by a web behind the frame."""
    o = blob([poly2([L1, L2, K]), (circ2(L1, .0190), .012), (circ2(L2, .0152), .016), (circ2(K, .0138), .016)], tol=.0008); c = (L1 + L2 + K) / 3; pk = blob([(lambda x, y: poly2([c + (q - c) * .46 for q in (L1, L2, K)])(x, y) - .0030, 0)], tol=.0005); g = pair(milled(o, *LK_Z, .0011, pockets=[(pk, .0050)], cut=(TI, EDGE)))
    e = (K + L2) / 2; d = unit(K - L2); n = v2(d[1], -d[0]); n = n if (L1 - e) @ n > 0 else -n; w = [e + n * a + d * b for a, b in ((-.0065, -.022), (-.0065, .004), (.0045, .004), (.0045, -.022))]; return cat([g, milled(round_poly(np.array(w), .003, 2), -.0206, .0206, .0010).tint(TI)])


def g_rocker():
    """Upper link: two milled dog-bones with a window."""
    d = unit(U2_ - U1); Lk = np.linalg.norm(U2_ - U1); o = blob([cap2(U1, U2_, .0085, .0085), (circ2(U1, .0166), .016), (circ2(U2_, .0145), .016)], tol=.0007); w = blob([cap2(U1 + d * Lk * .37, U1 + d * Lk * .64, .0040, .0036)], tol=.0004); return pair(milled(o, *UK_Z, .0011, holes=[w], cut=(TI, EDGE)))


def g_link_metal(): return pair(cat([bearing(L1, LK_Z[1], .0148), bearing(K, LK_Z[1], .0104)]))


def g_rocker_metal(): return pair(bearing(U1, UK_Z[1], .0130))


def g_arm_metal(): return pair(cat([bearing(L2, ARM_Z[1], .0122), bearing(U2_, ARM_Z[1], .0116)]))


def g_chips():
    """Inserts for the geometry: an oval chip in the lugs of the shock."""
    a = DA; X = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]]); o = blob([cap2((-.0030, 0), (.0030, 0), .0086, .0086)], tol=.0002); return pair(milled(o, .0190, .0216, .0006, back=False).xf(X).move((*M, 0)))


# ======================================================================================================================
# Frame hardware
# ======================================================================================================================
def g_frame_metal():
    """Bolt of the upper shock eye."""
    return pair(bolt((*M, .0214), (0, 0, 1), .0068, .0022, segs=14, tint='#c9ccd1'))


def _collar(): n = np.array([MD[1], -MD[0]]); return n if n[0] < 0 else -n              # backwards, square to the post


def g_collar_bolt(): p = MT + MD * .0050 - _collar() * .0240; return bolt((*p, .0072), (0, 0, 1), .0036, .0026, segs=9)


def g_frame_accent():
    """Seat clamp and headset rings."""
    n = _collar(); col = lathe([(.0186, -.0020), (.0202, -.0016), (.0208, -.0006), (.0208, .0096), (.0200, .0106), (.0158, .0106)], 25, (*MT, 0), (*MD, 0), angle=30); R3 = np.stack([[*n, 0], [*MD, 0], [0, 0, 1]], 1); ears = [boxg((.0105, .0098, .0058), (*(MT + MD * .0050 - n * .0232), s * .0043), R3, .0010) for s in (1, -1)]
    t0, t1 = B.T_HT0, B.T_HT1; hs = [lathe([(.0289, t0 + .0002), (.0299, t0 - .0004), (.0299, t0 - .0009), (.0291, t0 - .0015), (.0190, t0 - .0015)], 26, (*S0, 0), (*SU, 0), angle=30), lathe([(.0269, t1 - .0002), (.0281, t1 + .0009), (.0281, t1 + .0030), (.0262, t1 + .0042), (.0190, t1 + .0042)], 26, (*S0, 0), (*SU, 0), angle=30)]
    return cat([col, *ears, *hs])


def g_frame_black():
    """Cups of the bottom bracket, seat post."""
    cups = pair(lathe([(.0252, .0408), (.0252, .0440), (.0238, .0452), (.0208, .0479)], 21)); L = float(np.linalg.norm(CL - MT)); return cat([cups, lathe([(.0155, -.004), (.0155, L - .017), (.0150, L - .013), (0, L - .012)], 22, (*MT, 0), (*MD, 0))])


def g_ports():
    """Rubber grommets of the inner cables, on the side of brake lever and shifter they come from."""
    s = Front.get(); out = []
    for x, y in (PORTS[0][:2], PORTS[1][:2]): p = (x, y); n = s.nrm([p])[0]; k = n + np.array([.55, .45, 0]); out.append(lathe([(.0078, -.0030), (.0078, .0008), (.0066, .0024), (.0046, .0028), (.0034, .0012)], 12, (*p, float(s.W([p])[0])), k / np.linalg.norm(k), angle=40))
    return cat(out)


def on_arm(p, side=1): return np.array([*p, side * float(Arm.get()[0].z([p])[0])])


def sleeve(p, d): return lathe([(.0050, -.0130), (.0050, .0028), (.0043, .0038), (.0026, .0042)], 10, p, d, angle=40)              # rubber sleeve where the brake hose leaves the top of the stay


def g_swing_lines():
    """Shift cable and rear brake hose where they leave the swingarm."""
    M3, o = B.CAL_R; cal = lambda x, y, z: tuple(M3 @ np.array([x, y, z]) + o); H = B.DER_H
    sh = catm([(-.3585, .0060, .0740), (-.3680, .0050, .0860), (-.3840, .0030, .0945), (-.4150, -.0040, .0960), (-.4520, -.0060, .0990), (-.4720, -.0180, .0990), (-.4700, -.0380, .0960), (H[0] - .0060, H[1] - .0140, .0930)], 2)
    br = catm([(-.3220, .0985, -.0735), (-.3360, .0955, -.0732), (-.3490, .0950, -.0720), (-.3600, .0966, -.0712), cal(.0365, .0215, -.0078)], 3); fer = lathe([(.0033, 0), (.0033, .010), (.0024, .0115)], 8, sh[-1], sh[-1] - sh[-2])
    def port(path, sd):
        z = np.array([sd * float(Arm.get()[0].z([q[:2]])[0]) for q in path]); d = (path[:, 2] - z) * sd; i = int(np.argmax((d[:-1] < .0008) & (d[1:] >= .0008))); k = np.clip((.0008 - d[i]) / (d[i + 1] - d[i]), 0, 1); t = path[i + 1] - path[i]; n = np.array([0, 0, float(sd)]); return lathe([(.0064, -.0040), (.0064, .0008), (.0053, .0024), (.0026, .0030)], 12, path[i] + t * k, n + .45 * t / np.linalg.norm(t), angle=40)
    return cat([sweep(sh, .0024, 6, angle=100), port(sh, 1), sweep(br, .0027, 6, caps=False, angle=100), sleeve(br[5], br[5] - br[4]), B.fitting(cal(*B.CAL_IN), M3 @ np.array([1.0, 0, 0])), fer])


HOSE = np.array([.0025, .0604, -.0372]), np.array([(-.0060, .0790, -.0400), (-.0190, .0915, -.0432), (-.0420, .0950, -.0442)])      # brake hose: port in the shoulder above the bottom bracket, points up to the upright of the swingarm


def _seen(q): k = kin(q); return rot2(HOSE[0][:2], k['l'], -k['th']) + L2 - k['l']


def g_bow(): return cat([bow(_seen, *HOSE), collar((-.0368, .0942, -.0440), (.99, .07, -.14))])


def g_guide(): return skid(keep=circ2(L2, .0194))


def g_chain_guides(): return slider(chain_circles(B.CAGE_DA))


# ---- rubber
def rim_guard(chain, sel, j1, th, patch=None, side=None, ends=.010, row_uv=1.0):
    """Moulded guard over a piece of an edge: the rim profile of the samples `sel` up to profile point j1, lifted by th, thinning out to the skin along its border."""
    P, T = Front.get().rows[id(chain)]; i = np.asarray(sel); XY = chain.P[i][:, None] + chain.N[i][:, None] * P[i][:, :j1, :1]; X = np.concatenate([XY, P[i][:, :j1, 1:]], -1); s_ = chain.s[i]; Ts = along(X, s_, False, s_[-1]); Tp = np.concatenate([chain.N[i][:, None] * T[i][:, :j1, :1], T[i][:, :j1, 1:]], -1); N = unit(np.cross(Ts, Tp)); w = np.concatenate([-chain.N[i][:, None] * T[i][:, :j1, 1:], T[i][:, :j1, :1]], -1); N *= np.sign((N * w).sum(-1, keepdims=True)); N[:, 0, 2] = 0; N[:, 0] = unit(N[:, 0])
    k = np.minimum(1, np.minimum(s_ - s_[0], s_[-1] - s_) / ends) ** .6; h = np.repeat(k[:, None], j1, 1) * th; h[:, -1] = np.minimum(h[:, -1], .0); h[0] = h[-1] = -.0002; h[1:-1, -1] = -.0002; Y = X + N * h[..., None]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[len(i) // 2], axis=0), axis=1))]; g = grid(Y, angle=40); f, _ = face_normals(g.V, g.F); m = (N[len(i) // 2, 1] @ f[np.argmax(np.linalg.norm(f, axis=1))]); return Y, N, s_ - s_[0], L


def g_dt_guard():
    """Moulded guard under the bottom bracket and the lower half of the down tube."""
    c = (Front.get(), Front.back)[1]; s0 = np.interp(0, [0], [0]); d = (c.P - BC) @ DD; e = (c.P - BC) @ DN; a = np.degrees(np.arctan2(c.P[:, 1] - BC[1], c.P[:, 0] - BC[0])) % 360; k = np.flatnonzero(((a > 205) & (a < 330) & (np.linalg.norm(c.P - BC, axis=1) < BR + .002)) | ((d > 0) & (d < .33) & (e < -BR + .003))); return guard_mesh(c, k, 6, .0030)


def g_shuttle():
    """Pad on the down tube below the head tube, where the bike hangs over a tailgate."""
    c = (Front.get(), Front.back)[1]; d = (c.P - BC) @ DD; e = (c.P - BC) @ DN; k = np.flatnonzero((d > .435) & (d < .565) & (e < -BR + .003)); return guard_mesh(c, k, 6, .0028)


def guard_mesh(c, k, j1, th):
    Y, N, s_, L = rim_guard(c, k, j1, th); n, m = Y.shape[:2]; Y = np.concatenate([Y[:, ::-1] * [1, 1, -1], Y[:, 1:]], 1); u = s_ / .362; v = np.r_[-L[::-1], L[1:]] / .104 + .5; uv = B.atlas_uv('dtg', np.clip(u, 0, 1)[:, None] * np.ones(2 * m - 1), np.clip(v, 0, 1)[None] * np.ones((n, 1))); g = grid(Y, uv=uv, angle=42)
    f, ar = face_normals(g.V, g.F); mid = g.V[g.F].mean(1); out = np.concatenate([N[:, ::-1] * [1, 1, -1], N[:, 1:]], 1).reshape(-1, 3); from_ = Y.reshape(-1, 3); from scipy.spatial import cKDTree; q = out[cKDTree(from_).query(mid)[1]]
    if (f * q).sum() < 0: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy(); g.N = None; g.normals(42)
    return g


def g_stay_guard():
    """Rubber guard on top of the right chain stay against the beating chain; ribs come from the patch 'stay'."""
    s = Arm.get()[0]; w = swing_chains(0)[1]; k = np.flatnonzero((w.P[:, 1] < .040) & (w.P[:, 0] > -.352) & (w.P[:, 0] < -.108)); o = np.argsort(w.P[k, 0]); k = k[o]; th = .0034; rows = []; X = w.P[k]; NN = -w.N[k]; Ls = float(X[-1, 0] - X[0, 0]); cols = []
    for p, n in zip(X, NN):
        z0, h = float(zm(p)[0]), float(zh(p)[0]); t = min(1, min(p[0] - X[0, 0], X[-1, 0] - p[0]) / .012) ** .6; q = th * t; lo = p - n * .0150; cols.append([(*(p - n * .014), z0 - h - .0002), (*(p - n * .012), z0 - h - q * .8), (*(p + n * q * .5), z0 - h - q * .5), (*(p + n * q), z0 - h * .55), (*(p + n * q), z0 + h * .55), (*(p + n * q * .5 - n * .003), z0 + h + q * .5), (*(p - n * .012), float(s.z([p - n * .012])[0]) + q * .9), (*(p - n * .0165), float(s.z([p - n * .0165])[0]) + q * .7), (*(p - n * .0185), float(s.z([p - n * .0185])[0]) - .0002)])
    Y = np.array(cols); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y[len(Y) // 2], axis=0), axis=1))]; u = np.clip((X[:, 0] - X[0, 0]) / .292, 0, 1); uv = B.atlas_uv('stay', u[:, None] * np.ones(len(L)), np.clip(L / .072, 0, 1)[None] * np.ones((len(u), 1))); g = grid(Y, uv=uv, angle=42); f, ar = face_normals(g.V, g.F); c = g.V[g.F].mean(1); up = c[:, 1] > np.interp(c[:, 0], X[:, 0], X[:, 1]) + .001
    if (f[up, 1]).mean() < 0: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy(); g.N = None; g.normals(42)
    return g


def g_flap():
    """Rubber sheet that hangs from the bridge between tyre and lower link."""
    th, r = BRG; q = [(th - 1.3, r - .0050), (th - 2.6, r - .0046), (th - 4.2, r - .0044), (th - 5.8, r - .0034)]; w = [.0265, .0265, .0250, .0190]; P_ = [arc(a, k) for a, k in q]; zz = np.array([-1, -.8, -.4, 0, .4, .8, 1.0]); n = np.array([unit(p - A) for p in P_])
    f = lambda d: np.array([[(*(p + m * d), k * z) for z in zz] for p, m, k in zip(P_, n, w)]); top, low = f(.0009), f(-.0009); ring_ = lambda X: np.concatenate([X[0], X[1:, -1], X[-1, -2::-1], X[-2:0:-1, 0]]); return cat([grid(top, angle=50), grid(low, angle=50, flip=True), grid(np.stack([ring_(top), ring_(low)]), closed_v=True, angle=50)])


def g_flap_bolts(): th, r = BRG; return cat([bolt((*arc(th - 1.75, r - .0036), z), (-math.cos(math.radians(th - 1.75)), -math.sin(math.radians(th - 1.75)), 0), .0032, .0016, segs=8) for z in (-.018, .018)])


# ======================================================================================================================
# Livery
# ======================================================================================================================
def seg(x, y, a, b): """Signed distance to the infinite line through a, b (positive to its left)."""; d = unit(np.asarray(b, float) - a); return -(x - a[0]) * d[1] + (y - a[1]) * d[0]


NAME = logo('YAMAN', h=.0400, sx=1.18, slant=.22, gap=.16)
SIGN = [np.array(q, float) for q in ([(math.cos(math.radians(90 + 60 * i)) * .5, math.sin(math.radians(90 + 60 * i)) * .5) for i in range(6)], [(math.cos(math.radians(90 + 60 * i)) * .435, math.sin(math.radians(90 + 60 * i)) * .435) for i in range(6)],
                                     [(-.300, .235), (-.130, .235), (0, .060), (.130, .235), (.300, .235), (.083, -.055), (0, -.345), (-.083, -.055)])]      # sign of the brand: a Y with a point, in a hexagon


STACK = .4980                                         # where the names of the part makers stand along the top tube


def shadowed(ink, u, v, w, k0, k1, step, m=5):
    """Letters of colour k1 with a slanted shadow of colour k0."""
    ink.put(k0, np.minimum.reduce([ink.poly(u + k * step, v + k * step, w[0] + w[1]) for k in np.linspace(0, 1, m)]) - .1 * step); ink.put(k1, ink.poly(u, v, w[0]))


def design(tag, ink):
    """One body colour; the foot of the frame and the arm wear the second one, cut off by a slanted line with stripes in the accent colour. The name fills the flat side of the down tube."""
    what = tag[0] if isinstance(tag, tuple) else tag; x, y, z = ink.x, ink.y, ink.z; R = z > 0
    if what == 'arm': return design_arm(tag, ink)
    s, e = (x - BC[0]) * DD[0] + (y - BC[1]) * DD[1], (x - BC[0]) * DN[0] + (y - BC[1]) * DN[1] + BR; q, r = (x - TT0[0]) * TD[0] + (y - TT0[1]) * TD[1], -((x - TT0[0]) * TN[0] + (y - TT0[1]) * TN[1])
    foot = s - .118 - e * .75                                               # slanted cut across the foot of the down tube, going on over the seat tube
    ink.put(1, foot); ink.put(2, np.abs(foot - .0085) - .0030); ink.put(1, np.abs(foot - .0160) - .0014)
    if what == 'side':
        w = NAME[2]; m0 = .372; u, v = np.where(R, s - (m0 - w / 2), -(s - (m0 + w / 2))), e - .0205; ink.put(1, ink.poly(u, v, NAME[0]) - .0018); shadowed(ink, u, v, NAME, 1, 3, .0034); ink.put(2, ink.poly(u, v, NAME[1]))
        a = np.where(R, .330 - q, q - .205); ink.text(1, a, .0265 - r, 'KARBON GÖVDE  200 MM', .0062, .20)
        X = np.where(R, x - .0565, .0565 - x); ink.put(2, ink.poly(X / .036, (y - .1130) / .036, SIGN) * .036)                                    # the sign above the bottom bracket
        for i, t in enumerate(('KARGI   HALKA', 'TIRTIK   ZAPT')):           # who builds the parts, on the end of the top tube
            b = strokes(t, .0056, sx=1.0)[1]; ink.text(2, np.where(R, STACK + b / 2 - q, q - STACK + b / 2), .0168 + i * .0092 - r, t, .0056, .20)
    elif np.abs(z).mean() < .02:                                             # back of the seat tube, seen from behind: arrows
        h = (MT[0] - x) * MD[0] + (MT[1] - y) * MD[1]; f = ((x - MT[0]) * MN[0] + (y - MT[1]) * MN[1] < -.010) & (h > .02) & (h < .13)
        for i in range(3): ink.put(2, np.abs(h - .040 - i * .0125 + np.abs(z) * .75) - .0024, f * 1.0)


def design_arm(tag, ink):
    x, y, z = ink.x, ink.y, ink.z; ink.put(1, np.full(len(x), -1.0)); s, e = (x - _sa[0]) * SSD[0] + (y - _sa[1]) * SSD[1], (x - _sa[0]) * SSN[0] + (y - _sa[1]) * SSN[1]; R = z > 0; k = np.where(y > .030 + .2 * (x + .44), 1.0, 0.0)
    c = .255 + e * .8 - s; ink.put(0, c, k); ink.put(2, np.abs(c + .0085) - .0030, k); ink.put(0, np.abs(c + .0160) - .0014, k)
    if tag[1:] == ('ss',): h = .0140; w = logo('YAMAN', h=h, sx=1.15, slant=.2, gap=.16); u, v = np.where(R, .190 - s, s - .190 + w[2]), e + h * .47; ink.put(0, ink.poly(u, v, w[0]) - .0008); shadowed(ink, u, v, w, 0, 3, .0016, 3)
    if tag[1:] == ('cs',): a, b = ARM_LINES['cs']; d = unit(b - a); q, v = (x - a[0]) * d[0] + (y - a[1]) * d[1], -(x - a[0]) * d[1] + (y - a[1]) * d[0]; ink.text(2, np.where(R, q - .118, .118 + .0925 - q), v + .0052, 'TEK PARÇA KARBON', .0052, .20)


def painted():
    """Everything that wears the livery -> {node: Geo}, mask."""
    c = Canvas(2048); m = lambda g: (g, g.mirror_z())
    s = Front.get()
    for g, tag in s.pieces():
        if tag == 'side': [c.side('Frame', q, SIDES, 'side') for q in m(g)]
        else: g, t = m(g); c.add('Frame', g, g.UV, 'rim', twin=t)
    for q in m(tunnel()): c.solid('Frame', q, 1)
    c.solid('Frame', g_tower(), 1)
    for i, s in enumerate(Arm.get()):
        for g, tag in s.pieces():
            if i: [c.solid('Swingarm', q, 1) for q in m(g)]
            elif tag == 'side': [c.side('Swingarm', q, ARM_LINES, 'arm') for q in m(g)]
            else: g, t = m(g); c.add('Swingarm', g, g.UV, ('arm', 'rim'), twin=t)
    c.solid('Swingarm', cat([g_bridge(), g_eyes()]), 1); return c.finish(design)


# ======================================================================================================================
# Assembly
# ======================================================================================================================
MASK = {}


def p_frame():
    g, MASK['m'] = painted(); MASK['arm'] = g['Swingarm']
    yield 'Frame', 'PAINT_Frame', g['Frame']
    yield 'Frame', 'Metal', g_frame_metal()
    yield 'Frame', 'PAINT_Accent', g_frame_accent()
    yield 'Frame', 'Black', B.post_print(MT, MD, .0130)
    yield 'Frame', 'Black', cat([g_frame_black().tint(B.BLK), collar(HOSE[0], (-.78, .59, -.20)).tint('#18191b')])
    yield 'Frame', 'Satin', g_chips().tint('#2b2c2f')


def p_swing():
    if 'arm' in MASK: yield 'Swingarm', 'PAINT_Frame', MASK['arm']
    yield 'Swingarm', 'Satin', cat([B.g_dropouts(), B.g_brake_bracket()]).tint(B.BLK)
    yield 'Swingarm', 'Metal', cat([B.g_dropout_bolts(), B.g_bracket_bolts(), g_arm_metal(), g_flap_bolts()])
    yield 'Swingarm', 'Black', g_bow().tint('#18191b')


def p_linkage():
    yield 'Link', 'AnoMatt', g_link()
    yield 'Link', 'Metal', g_link_metal()
    yield 'Rocker', 'AnoMatt', g_rocker()
    yield 'Rocker', 'Metal', g_rocker_metal()


def p_shock(): yield from SHOCK.parts(M, K)


def p_drive():
    for n, m, g in B.PARTS['drivetrain']():
        if n != 'Idler' and g.tris: yield n, m, g


def p_guards():
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_shuttle(), g_ports().tint('#242527')])
    yield 'Swingarm', 'Rubber', cat([g_stay_guard(), g_flap().tint('#26272a')])


PARTS = {**B.PARTS, 'frame': p_frame, 'swingarm': p_swing, 'linkage': p_linkage, 'shock': p_shock, 'drivetrain': p_drive, 'guards': p_guards}


def assemble(names):
    bucket = {}
    for n in names:
        for node, mat_, g in PARTS[n]():
            if mat_ in B.FIN: g, mat_ = B.on_finish(g, mat_), 'Parts'
            bucket.setdefault((node, mat_), []).append(g)
    return {k: cat(v) for k, v in bucket.items()}


def check(bucket):
    """Do parts cut into each other anywhere in the travel? Overlapping triangles away from the pivots and the air between tyre, frame and saddle, in mm."""
    from mathutils import Vector
    g = lambda *n: cat([Geo(v.V, v.F, np.zeros((len(v.F), 3, 3))) for k, v in bucket.items() if k[0] in n]); G = {'frame': g('Frame'), 'crank': g('Crank'), 'arm': g('Swingarm'), 'wheel': g('RearWheel'), 'link': g('Link'), 'rocker': g('Rocker'), 'shock': g('ShockBody'), 'shaft': g('ShockShaft')}
    pairs = [('frame', 'arm'), ('frame', 'wheel'), ('frame', 'link'), ('frame', 'rocker'), ('frame', 'shock'), ('frame', 'shaft'), ('arm', 'wheel'), ('arm', 'link'), ('arm', 'rocker'), ('arm', 'shock'), ('arm', 'shaft'), ('link', 'shock'), ('link', 'wheel'), ('link', 'shaft'), ('rocker', 'shock'), ('rocker', 'wheel'), ('crank', 'arm'), ('crank', 'link'), ('shock', 'wheel')]
    for t in (0, .05, .10, .15, .20):
        q = kin(t); mv = {'arm': (L2, q['l'], q['th']), 'wheel': (L2, q['l'], q['th']), 'link': (L1, L1, q['a']), 'rocker': (U1, U1, q['up']), 'shock': (M, M, q['sh']), 'shaft': (K, q['k'], q['sh'])}; now, tree = {}, {}
        for n, x in G.items(): o, p, a = mv.get(n, (L1, L1, 0)); now[n] = Geo(x.V.copy(), x.F).rz(a, o).move((*(p - o), 0)); tree[n] = B.bvh_of([now[n]])
        piv = np.array([L1, U1, M, q['l'], q['u'], q['k']]); out = []
        for a, b in pairs:
            i = np.array([x[0] for x in tree[a].overlap(tree[b])], int)
            if not len(i): continue
            c = now[a].V[now[a].F[np.unique(i)]].mean(1); c = c[np.linalg.norm(c[:, None, :2] - piv, axis=2).min(1) > .0215]
            if len(c): out.append(f'{a}/{b} {len(c)} at {np.round(c.mean(0) * 1000).astype(int).tolist()}')
        w = now['wheel']; near = lambda n: 1000 * min(tree[n].find_nearest(Vector(v))[3] for v in w.V[(np.hypot(w.V[:, 0] - q['ax'][0], w.V[:, 1] - q['ax'][1]) > .34)][::2].tolist())
        print(f'{t * 1000:4.0f} mm: tyre to frame and saddle {near("frame"):.1f}, to swingarm {near("arm"):.1f}, to lower link {near("link"):.1f} |', '; '.join(out) or 'nothing touches')
    for t in (.10, .15, .18, .20):                                          # fork: tyre, crown and fender against the frame
        tr = B.bvh_of([G['frame']]); f = g('ForkLower', 'FrontWheel'); f.move((*(SU * t), 0)); i = np.array([x[1] for x in tr.overlap(B.bvh_of([f]))], int); near = min(tr.find_nearest(Vector(v))[3] for v in f.V[(f.V[:, 0] < .62) & (np.abs(f.V[:, 2]) < .05)].tolist())
        print(f'{t * 1000:4.0f} mm at the fork: {near * 1000:.1f} mm to the frame,', f'{len(np.unique(i))} overlap at {np.round(f.V[f.F[np.unique(i)]].mean((0, 1)) * 1000).astype(int).tolist()}' if len(i) else 'nothing touches')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default=','.join(PARTS)); ap.add_argument('--out', default='assets/models/bike_v.glb'); ap.add_argument('--warm', type=float, default=0); ap.add_argument('--fast', action='store_true'); ap.add_argument('--kin', action='store_true'); ap.add_argument('--check', action='store_true'); ap.add_argument('--whole', action='store_true'); a = ap.parse_args()
    bkit.reset()
    if a.kin: return kin_table()
    own_atlas(); adopt()
    if a.warm: B.DEADLINE[0] = a.warm
    try:
        bucket = assemble(a.parts.split(',')); bucket = bucket if a.whole or a.check else B.split(bucket, False)
        if a.check: return check(bucket)
        if not a.fast: bucket = B.finish(bucket, 'v')
    except B.OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    tmp = os.path.join(B.CACHE, 'tex_v'); os.makedirs(tmp, exist_ok=True); tex = {}; f = lambda n: os.path.join(tmp, n + '.webp'); BC_ = 'baseColorTexture'
    if 'm' in MASK: tex['PAINT_Frame'] = {BC_: B.save_mask(MASK['m'], f('PAINT_Frame'))}
    k = ('ForkLower', 'PAINT_Fork')
    if k in bucket: _, M_ = B.fork_paint([bucket[k]]); tex['PAINT_Fork'] = {BC_: B.save_mask(M_, f('PAINT_Fork'))}
    if any(k[1] == 'PAINT_Rim' for k in bucket): tex['PAINT_Rim'] = {BC_: B.save_mask(B.rim_mask(), f('PAINT_Rim'))}
    base, orm, nor, alpha = atlas_images(); tex['Parts'] = tex['Rotor'] = {BC_: B.save_color(base, f('Parts'), 92, alpha), 'metallicRoughnessTexture': B.save_mask(orm, f('Parts_orm')), 'normalTexture': B.save_mask(nor, f('Parts_normal'))}
    if any(k[1] == 'Plate' for k in bucket):
        from PIL import Image
        Image.fromarray(np.round(B.plate_image() * 255).astype(np.uint8), 'RGBA').save(f('Plate'), lossless=True, quality=100, method=6, exact=True); tex['Plate'] = {BC_: f('Plate')}
    for k in sorted(bucket): print('   ', k, bucket[k].tris)
    B.write_glb(a.out, bucket, tex, B.chain_instances() if 'drivetrain' in a.parts else None); slim(os.path.join(B.ROOT, a.out)); print('    textures KB:', {os.path.basename(v)[:-5]: os.path.getsize(v) // 1024 for t in tex.values() for v in t.values()})


if __name__ == '__main__': main()
