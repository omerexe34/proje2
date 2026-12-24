"""YAMAN, the race bike with a carbon monocoque and a virtual pivot -> assets/models/bike_v.glb

    PY=python3      # 3.13 with tools/bake/requirements.txt
    $PY tools/blender/bike_v.py                      # everything; --fast, --warm, --parts and --out as in bike.py
    $PY tools/blender/bike_v.py --kin                # only the table of the rear suspension
    $PY tools/blender/bike_v.py --check              # do parts touch anywhere in the travel?

Fork, wheels, drivetrain, brakes, bar, saddle, the atlas and the writer come from bike.py, the way of modelling from frame_kit.py; adopt() hands bike.py the
pivots of this frame.

Rear suspension   A four-bar: the swingarm hangs on two short links that turn in opposite directions. The lower link L1-L2 sits right behind the bottom
                  bracket, turns clockwise (seen from the right) and pushes the eye K of the shock towards M in the post; the upper link U1-U2 hangs nearly
                  upright on the frame and turns the other way. kin() solves it exactly; src/render/bikeRig.js does the same from extras.rig (kind 'vpp').
Front triangle    One shell, drawn as an outline in the side view with a profile on every corner. A steep straight top tube, a soft knee, a level piece and a
                  tight bend up into the short seat tube; a thin strut under a small window; a broad post between top tube and down tube that takes up the
                  head of the shock; a slim down tube with a flatter foot. Every upper edge carries a crease.
Swingarm          One piece: a gently bent sheet with a straight slim seat stay, a level chain stay, a short upright and a bridge in front of the tyre.
Livery            One colour for frame and arm, the name along the down tube, all covers, guards and links black (design()).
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
L1 = v2(-.0042, .0815)                                # lower link: on the frame, in a tongue above the bottom bracket
L2 = v2(-.0440, -.0195)                               # lower link: on the swingarm, right behind the bottom bracket
U1 = v2(.0130, .3160)                                 # upper link: on the frame, where the strut begins
U2_ = v2(.0480, .2160)                                # upper link: on the swingarm
K = v2(-.0740, .1355)                                 # lower link: eye of the shock
M = v2(.1710, .2255)                                  # shock: in the post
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
CL = v2(-.1731, .4780)                                # saddle clamp (bike.py)
MD = unit(v2(-.546, .838)); MN = v2(MD[1], -MD[0])    # seat tube: up along it, square to it forwards
MT = CL - MD * .0640                                  # its top
SP = lambda s, h=0.: MT - MD * s + MN * h             # seat tube: s down from its top, h forwards of its middle
BC, BR = v2(.0035, -.0045), .0330                     # shell of the bottom bracket, seen from the side
_d = lambda a: (v2(math.cos(a), math.sin(a)), v2(-math.sin(a), math.cos(a)))
DA = math.radians(54.95); DD, DN = _d(DA); _p = v2(.2100, .1520); _o = _p + DD * ((BC - _p) @ DD)
DP = lambda s, e: _o + DD * s + DN * e                # down tube, main piece: s along, e above its lower edge
EA = math.radians(44.0); ED, EN = _d(EA)
EP = lambda s, e: BC - EN * BR + ED * s + EN * e      # its foot, flatter, from the bottom bracket up to the post
TT0, TT1 = HT(.6825, -.0263), v2(.2030, .4040); TD = unit(TT1 - TT0); TN = v2(TD[1], -TD[0])
TP = lambda s, e: TT0 + TD * s - TN * e               # top tube: s backwards, e below its upper edge
LV0, LV1 = v2(.1550, .3800), v2(-.0750, .3705); LD = unit(LV1 - LV0); LN = v2(LD[1], -LD[0])
LP = lambda s, e: LV0 + LD * s - LN * e               # the level piece in front of the seat tube
HD = unit(K - M); HN = v2(HD[1], -HD[0]); HN = HN if HN[1] > 0 else -HN     # shock: along and square to it
PX0, PX1 = .1575, .1975                               # post: its rear and its front edge


def cross(p, d, q, e): m = np.array([d, -e]).T; return p + d * np.linalg.solve(m, q - p)[0]


def ring(r, a=68): a = math.radians(a); return rim(r * .55, r * math.sin(a), r * (1 - math.cos(a)), rd=1)


SOCK = (.0150, .2285, .0345, .0330)                   # the post takes up the head of the shock: half width, middle, half height and depth of the socket


def zopen(p):
    """Half width of the socket at a point of the side view: here the walls of the post start."""
    q = np.asarray(p, float).reshape(-1, 2); w, y, h, _ = SOCK; return np.where(np.abs(q[:, 0] - PX0) < .0035, w * np.clip(1 - np.clip(np.abs(q[:, 1] - y) / h, 0, 1) ** 4, 0, 1) ** (1 / 4), 0)


TH, WH = .0312, .0424                                 # height of the top tube and of the down tube beside the large window
CREASE, CR_W = .0045, .0022                           # the line of light along the upper edges: rounding of the crease, and how much broader the top faces are for it
KNEE, BEND, KINK = cross(TT0, TD, LV0, LD), cross(LV0, LD, SP(0, .0190), MD), cross(EP(0, 0), ED, DP(0, 0), DD)
FOOT = SP(.0920, -.0196)                              # where the back of the seat tube turns into the underside
UP_, LOW = (lambda w, z: rim(w + CR_W, z, .0088, .0018, .0042, CREASE)), (lambda w, z, n=.0118: rim(w, z, n, .0016, .0048, .0016, .25))      # upper edges carry a clear crease, lower ones are rounder


def front_chains():
    nose = Chain([(*HT(.587, .0288), 0, ring(.0288)), (*HT(.606, .0284), .012, ring(.0284)), (*HT(.636, .0256), .014, ring(.0256)), (*HT(.668, .0256), .014, ring(.0256)), (*HT(.690, .0268), 0, ring(.0268))], ds=.052, da=12)
    top = Chain([(*HT(.690, -.0268), 0, ring(.0268)), (*TT0, .0060, rim(.0150, .0258, .0150, rd=.85)), (*TP(.045, 0), .01, rim(.0148, .0240, .0100, .0018, .0042, CREASE)), (*TP(.120, 0), .01, UP_(.0116, .0224)), (*TP(.230, 0), .01, UP_(.0114, .0218)), (*KNEE, .052, UP_(.0118, .0222)), (*LP(.060, 0), .01, UP_(.0110, .0206)), (*LP(.170, 0), .01, UP_(.0108, .0202)),
                 (*BEND, .036, UP_(.0108, .0202)), (*SP(.026, .0190), .01, rim(.0105, .0192, .0100, rd=.55)), (*SP(0, .0190), 0, ring(.0190))], ds=.052, da=12)
    ln = lambda p, d: (p, d); a0 = U1 + .0145 * v2(math.cos(math.radians(205)), math.sin(math.radians(205))); t0 = v2(-math.sin(math.radians(205)), math.cos(math.radians(205))); a1 = U1 + .0145 * v2(math.cos(math.radians(328)), math.sin(math.radians(328))); t1 = v2(-math.sin(math.radians(328)), math.cos(math.radians(328)))
    b0, b1 = v2(.0000, .3190), v2(.1300, .2960); under = unit(b0 - FOOT); strut = unit(b1 - v2(.0550, .3110))
    back = Chain([(*SP(0, -.0190), 0, ring(.0190)), (*SP(.026, -.0192), .01, rim(.0105, .0192, .0100, rd=.75)), (*SP(.044, -.0194), .01, LOW(.0106, .0197, .0100)), (*FOOT, .038, LOW(.0110, .0204, .0098)), (-.0450, float(FOOT[1] + under[1] / under[0] * (-.0450 - FOOT[0])), .01, LOW(.0112, .0204, .0090)), (*cross(FOOT, under, a0, t0), .0055, LOW(.0125, .0200, .0060))]
                 + arc_pts(U1, .0145, 205, 328, 4, rim(.0140, .0200, .0045)) + [(*cross(b1, strut, a1, t1), .0045, LOW(.0110, .0186, .0060)), (.0900, float(b1[1] + strut[1] / strut[0] * (.0900 - b1[0])), .01, LOW(.0092, .0176, .0072)), (*cross(b1, strut, v2(PX0, .2), v2(0, 1.)), .029, LOW(.0110, .0212, .0084)), (PX0, .2590, .004, rim(.0190, .0256, .0062)), (PX0, .2040, .004, rim(.0200, .0272, .0062)),
                    (*cross(v2(PX0, .2), v2(0, 1.), v2(.142, .150), v2(.905, .8165)), .021, rim(.0192, .0316, .0086, .0018, .0042, CREASE)), (.1060, .1175, .02, rim(.0192, .0338, .0088, .0020, .0045, CREASE)), (.0490, .0660, .016, rim(.0222, .0356, .0078, .0018, .0042, CREASE)), (.0200, .0632, .010, rim(.0300, .0384, .0046)), (.0085, .0355, .010, rim(.0340, .0402, .0036))]
                 + arc_pts(BC, BR, 118, 314, 5, rim(.0355, .0410, .0035)) + [(*EP(.050, 0), .02, rim(.0240, .0392, .0112)), (*EP(.110, 0), .02, LOW(.0150, .0350, .0128)), (*KINK, .060, LOW(.0146, .0342, .0124)), (*DP(.340, 0), .03, LOW(.0142, .0336, .0122)), (*DP(.560, 0), .03, LOW(.0140, .0330, .0122)), (*cross(DP(0, 0), DD, HT(.6005, 0), SF), .0150, rim(.0150, .0306, .0150, rd=.5)), (*HT(.6005, -.0286), .0085, rim(.018, .0276, .019, rd=.85)), (*HT(.587, -.0288), 0, ring(.0288))], ds=.052, da=12)
    cF = cross(TP(0, TH), TD, DP(0, WH), DD); c1, c2 = cF + TD * .0400, cF - DD * .0400; low = lambda y: DP(0, WH) + DD * ((y - DP(0, WH)[1]) / DD[1]); c5 = cross(TP(0, TH), TD, v2(PX1 + .0015, .3), v2(0, 1.)); DUP = rim(.0186, .0334, .0086, .0020, .0045, CREASE)
    hole = Chain([(*c1, .0075, rim(.0110, .0236, .0098)), (*c2, .0075, rim(.0130, .0270, .0094)), (*(c2 - DD * .060), .02, DUP), (*(low(.259) + DD * .080), .02, DUP), (*low(.2590), .015, rim(.0192, .0330, .0086, .0018, .0045, CREASE)), (PX1 - .0005, .2592, .013, rim(.0165, .0296, .0086)), (PX1, .2950, .01, rim(.0140, .0252, .0084)), (PX1 + .0010, .3350, .01, rim(.0112, .0226, .0084)), (*c5, .024, LOW(.0106, .0218, .0098)), (*TP(.230, TH), .02, LOW(.0102, .0210, .0108)), (*TP(.110, TH), .02, LOW(.0102, .0214, .0108))], closed=True, ds=.052, da=12)
    slot = Chain([(.0500, .3512, .0095, LOW(.0100, .0200, .0074)), (.1565, .3556, .0125, LOW(.0106, .0212, .0076)), (.1565, .3186, .0125, rim(.0122, .0204, .0072, .0014, .0036, CREASE)), (.1000, .3270, .01, rim(.0114, .0176, .0070, .0014, .0036, CREASE)), (.0520, .3342, .0085, rim(.0118, .0190, .0070, .0014, .0036, CREASE))], closed=True, ds=.052, da=15)
    back.refine(lambda m, l: (zopen(m) > 1e-5) & (l > .0125))
    return nose, top, back, hole, slot


BANDS = [(DP(.275, .0215), DP(.585, .0215), .0012, .0010, 3, .046), (v2(.0720, .0520), v2(.1450, .1210), .0010, .0010, 3, .040), (TP(.080, .0148), TP(.245, .0148), .0008, .0008, 1, .046), (LP(.012, .0125), LP(.098, .0125), .0006, .0006, 1, .040), (LP(.150, .0230), LP(.205, .0220), .0008, .0008, 2, .036), (v2(.0640, .3210), v2(.1360, .3078), .0005, .0006, 1, .040), (v2(.1780, .3300), v2(.1775, .2800), .0008, .0008, 2, .034), (SP(.032), SP(.066), .0005, .0007, 1, .036)]


class Front:
    """The shell of the front triangle, kept because guards, ports and letters need its surface."""
    _s = None

    @classmethod
    def get(c):
        if c._s is None:
            nose, top, back, hole, slot = front_chains(); gd = [(*HT(t), np.interp(t, [.587, .606, .636, .668, .690], [.0288, .0284, .0256, .0256, .0268])) for t in (.587, .600, .620, .650, .675, .690)] + [(*SP(s), .0190) for s in (0, .008, .018)] + [(*BC, .0413), (*U1, .0206)]
            dots = np.array([HT(t) for t in (.600, .620, .650, .675)] + [HT(t, -.0115) for t in (.612, .655)] + [SP(s) for s in (.004, .017)])
            c.nose, c.top, c.back, c.hole, c.slot = nose, top, back, hole, slot; c._s = Shell([('rim', nose), ('cut', [HT(.690, w) for w in (.006, -.006)]), ('rim', top), ('cut', [SP(0, w) for w in (.004, -.004)]), ('rim', back), ('cut', [HT(.587, w) for w in (-.006, .006)])], [hole, slot], gd, BANDS, zfun=zopen, gap=.026, ang=DA, rows=(0, 2, 4, 6, 7), dots=dots, kernel='cubic', smooth=lambda p: np.where(np.abs((p - S0) @ SF) < .032, .02, .12))
        return c._s


def g_socket():
    """Inside of the post around the head of the shock: walls from the open rim to a floor. The floor is a shallow V: a flat one, seen exactly edge-on from the side, flickers through the skin."""
    P, T = Front.get().rows[id(Front.back)]; c = Front.back; z = zopen(c.P); k = np.flatnonzero(z > 1e-5); k = np.r_[k[0] - 1, k, k[-1] + 1]; E = np.c_[c.P[k], np.r_[0, z[k[1:-1]], 0]]; L = np.vstack([E, E[-2:0:-1] * [1, 1, -1]]); n = len(L); m = L.mean(0); d = SOCK[3]; F_ = L + [d, 0, 0]; F_[:, 0] -= .005 * np.abs(L[:, 2]) / SOCK[0]; V = np.vstack([L, F_]); i = np.arange(n); j = (i + 1) % n; F = np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)])
    fn, _ = face_normals(V, F); mid = V[F].mean(1); fl = (fn * (m - mid) * [0, 1, 1]).sum(1) < 0; F[fl] = F[fl][:, ::-1]; g = Geo(V, F); g.normals(50); c_ = np.vstack([F_, [m[0] + d, *F_.mean(0)[1:]]]); G = np.array([(a, (a + 1) % n, n) for a in range(n)]); q, _ = face_normals(c_, G); G = G if q[:, 0].mean() < 0 else G[:, ::-1]; h = Geo(c_, G); h.normals(50); return cat([g, h])


# ======================================================================================================================
# What bike.py has to know about this frame
# ======================================================================================================================
SSD = v2(-.9293, -.3693); SSN = v2(SSD[1], -SSD[0]); SS = lambda s, e: U2_ + SSD * s + SSN * e      # seat stay: one straight line from the upper pivot to the axle; s backwards, e above its middle
_ss = lambda x: float(SS((U2_[0] - x) / -SSD[0], 0)[1])
CS_R = [(*L2, .0410, .0150, .0055, .005), (-.0800, -.0090, .0428, .0185, .0075, .0062), (-.1400, -.0070, .0462, .0215, .0090, .007), (-.2100, -.0040, .0512, .0205, .0095, .0072), (-.3000, .0000, .0640, .0180, .0095, .0072), (-.3800, .0030, .0790, .0155, .0085, .0070), (-.4380, .0100, .0850, .0165, .0070, .0060)]
SS_ROWS = [(*U2_, .0430, .0150, .0055, .005), *[(x, _ss(x), z, h, w, r) for x, z, h, w, r in ((-.0750, .0436, .0150, .0066, .006), (-.1300, .0450, .0148, .0074, .0062), (-.2000, .0486, .0146, .0080, .0064), (-.2750, .0585, .0144, .0080, .0064), (-.3350, .0722, .0142, .0080, .0064), (-.3850, .0815, .0140, .0075, .0060))], (-.4380, _ss(-.4380), .0850, .0140, .0070, .0060)]
BRG = (23.6, .3905)                                   # bridge in front of the tyre: angle from the axle, radius
ARM_Z = (.0372, .0490)                                # pivot eyes of the swingarm, from / to
L2_Z = .0501                                          # the outer skin at the lower link's bolt bulges a little further out
SHOCK = Shock(float(np.linalg.norm(K - M)), top=(.0126, .0130), low=(.0117, .0126), can=(.0480, .0120, .0870), head=.0400, coil=6.3, dial=0, neck=.0190, seg=19)
PORTS = [(.4405, .5563), (.4294, .5450)]              # x, y of the cable ports in the black cover, between its two screws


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
        a, b, r, p = B.HOSES[h]; x, y = q; e = np.array([x, y, float(Front.get().W([(x, y)])[0]) + .0040]); B.HOSES[h] = (a, b, r, [p[0], p[1], B.hose_bend(h, e), e])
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
# Swingarm: one piece; stays, uprights in front of the tyre, a bridge between them
# ======================================================================================================================
def arc(th, r): a = math.radians(th); return np.array([A[0] + r * math.cos(a), A[1] + r * math.sin(a)])


ZM = np.array([(-.500, .0850), (-.438, .0850), (-.380, .0812), (-.300, .0700), (-.215, .0528), (-.140, .0470), (-.080, .0436), (.070, .0431)]); ZH = np.array([(-.500, .0074), (-.438, .0074), (-.380, .0092), (-.300, .0105), (-.215, .0110), (-.140, .0092), (-.080, .0068), (.070, .0059)])
ZX = np.linspace(-.5, .07, 115); _sm = lambda T: np.convolve(np.pad(np.interp(ZX, *T.T), 4, mode='edge'), np.ones(9) / 9, 'valid'); ZM, ZH = np.stack([ZX, _sm(ZM)], 1), np.stack([ZX, _sm(ZH)], 1)      # middle plane and half thickness of the arm, side to side one smooth sheet
_in = .0005 * np.clip((-.405 - ZX) / .015, 0, 1); ZM[:, 1] += _in; ZH[:, 1] -= _in      # a millimetre off its inside around the axle: air for the ring that turns with the cassette
zm, zh = (lambda p: np.interp(np.asarray(p, float).reshape(-1, 2)[:, 0], *ZM.T)), (lambda p: np.interp(np.asarray(p, float).reshape(-1, 2)[:, 0], *ZH.T))
CSB = lambda x: .0004 - .0305 + (.0177) * np.clip((-.120 - x) / .270, 0, 1)      # lower edge of the chain stay; its upper one is level
CST = .0180


def swing_chains(inner):
    """Outline and window of the arm. Both faces use the same silhouette; the outer one has a broad bevel, the inner one a small one."""
    def rp(p, nb=.0078, top=.42, bul=0.0):
        z = float(zh(p)[0]) + bul; return rim(.0040, z * .97, .0035, .0008, .0025, .0010) if inner else rim(z * top, z, nb, .0008, .0025, .0032)
    r = lambda x, y, q, **k: (x, y, q, rp((x, y), **k)); a = lambda c, rad, a0, a1, n, **k: [(*q[:3], rp(q[:2], **k)) for q in arc_pts(c, rad, a0, a1, n)]
    out = Chain([r(-.4502, .0349, .013, nb=.005)] + a(A, .0212, 150, 262, 3, nb=.004) + [r(-.3900, CSB(-.39), .03), r(-.1200, CSB(-.12), .05), r(-.0650, -.0336, .02)] + a(L2, .0153, 268, 380, 3, nb=.0045) + [r(-.0325, .0220, .03), r(-.0100, .0950, .05), r(.0180, .1655, .034)] + a(U2_, .0153, -45, 111.7, 3, nb=.0045) +
                [r(*SS(.080, .0150), .03), r(*SS(.200, .0149), .05), r(*SS(.360, .0148), .035)], closed=True, ds=.070, da=16)
    win = Chain([r(*SS(.0790, -.0150), .026), r(-.0460, .0965, .03), r(-.0762, CST, .024), r(-.2300, CST, .03), r(-.3920, CST, .0045, nb=.0050), r(*SS(.4730, -.0135), .0045, nb=.0050), r(*SS(.360, -.0142), .03), r(*SS(.210, -.0148), .04)], closed=True, ds=.070, da=16); return out, win


ARM_LINES = []                                        # outline and window of its outer face


class Arm:
    _s = None

    @classmethod
    def get(c):
        if c._s is None:
            c._s = []
            for inner in (0, 1):
                o, w = swing_chains(inner); ARM_LINES[:] = ARM_LINES or [o, w]; gd = [(*L2, float(zh(L2)[0])), (*U2_, float(zh(U2_)[0])), (*A, float(zh(A)[0]))]; bd = [] if inner else [(v2(-.350, .0025), v2(-.115, -.0060), .0012, .0010, 3, .045), (SS(.420, 0), SS(.105, 0), .0009, .0009, 2, .045), (v2(-.0480, .050), v2(-.0290, .115), .0008, .0008, 2, .034)]
                c._s.append(Shell([('rim', o)], [w], gd, bd, base=zm, side=-1 if inner else 1, gap=.036 if inner else .028, rows=(0, 2, 5, 7) if inner else (0, 2, 4, 6, 7)))
        return c._s


def g_bridge():
    """Yoke between the uprights, a blade across the front of the tyre."""
    th, r = BRG; n = arc(th, 1) - A; t = v2(-n[1], n[0]); rows = [(*arc(th, r + d), z, (h, h, b, b, .0045, .0045, .001, .001, 0)) for z, h, b, d in ((-.0425, .0074, .0104, 0), (-.030, .0070, .0100, .0004), (0, .0066, .0096, .0010), (.030, .0070, .0100, .0004), (.0425, .0074, .0104, 0))]; return Tube(rows, 2, lat=(*t, 0), k=2).geo()


def g_fender():
    """Black guard on the stays above the bridge: it keeps the mud of the tyre off the shock."""
    p = [SS(.0560, .0166), SS(.0850, .0198), SS(.1180, .0178), SS(.1470, .0156)]; w = [.0300, .0400, .0425, .0360]; n = np.array([unit(SSN + SSD * k) for k in (-.10, -.02, .06, .10)]); zz = np.array([-1, -.8, -.4, 0, .4, .8, 1.0]); rise = .0030 * (1 - np.abs(zz) ** 3)
    f = lambda d: np.array([[(*(q + m * (d + h)), k * z) for z, h in zip(zz, rise)] for q, m, k in zip(p, n, w)]); top, low = f(.0024), f(0.0); ring_ = lambda X: np.concatenate([X[0], X[1:, -1], X[-1, -2::-1], X[-2:0:-1, 0]]); return cat([out_of(grid(top, angle=50), (0, 1, 0)), out_of(grid(low, angle=50), (0, -1, 0)), solid_ring(ring_(top), ring_(low))])


def out_of(g, d):
    """The same sheet with its faces turned to look along d."""
    n, a = face_normals(g.V, g.F)
    if ((n * a[:, None]).sum(0) @ np.asarray(d, float)) < 0: g.F = g.F[:, ::-1].copy(); g.N = None; g.normals(50)
    return g


def solid_ring(a, b):
    """Band between two closed lines of the same length, looking away from their middle."""
    g = grid(np.stack([a, b]), closed_v=True, angle=50); n, _ = face_normals(g.V, g.F); m = g.V[g.F].mean(1) - g.V.mean(0)
    if (n * m).sum() < 0: g.F = g.F[:, ::-1].copy(); g.N = None; g.normals(50)
    return g


# ======================================================================================================================
# Links, pivots
# ======================================================================================================================
TI, EDGE = '#1d1e21', '#b9bdc3'                         # links: black, their edges cut afterwards to bare metal
LK_Z, UK_Z = (.0203, .0332), (.0281, .0366)


def bearing(p, z, r, bolt_r=None, cap='#8d9196', shell='#5d6066', h=.0018, sink=.0006):
    """Pivot seen from the right: ground outer ring, dark seal, bolt head with a hexagon. z: face it sits on; sink: how far the ring reaches down into a rounded skin."""
    b = bolt_r or r * .60; n_ = 16 if r > .0110 else 14; a = lathe([(r, z - sink), (r, z + .0005), (r - .0006, z + .0011), (r * .83, z + .0011)], n_, (*p, 0), angle=30).tint(shell); s = lathe([(r * .84, z + .0003), (b * .9, z + .0005)], n_, (*p, 0)).tint('#17181a'); return cat([a, s, bolt((*p, z + .0002), (0, 0, 1), b, h, hexr=b * .52, segs=12 if r > .0110 else 10, tint=cap)])


def g_link():
    """Lower link: two milled cheeks with a pocket, joined by a web behind the frame. It reaches from the swingarm over its pivot up to the shock."""
    o = blob([poly2([L1, L2, K]), (circ2(L1, .0185), .010), (circ2(L2, .0148), .014), (circ2(K, .0136), .014)], tol=.0008); c = (L1 + L2 + K) / 3; pk = blob([(lambda x, y: poly2([c + (q - c) * .50 for q in (L1, L2, K)])(x, y) - .0032, 0)], tol=.0005); g = pair(milled(o, *LK_Z, .0011, pockets=[(pk, .0050)], cut=(TI, '#7b8087')))
    e = L2 + (K - L2) * .47; d = unit(K - L2); n = v2(d[1], -d[0]); n = n if (L1 - e) @ n > 0 else -n; w = [e + n * a + d * b for a, b in ((-.0050, -.020), (-.0050, .018), (.0050, .018), (.0050, -.020))]; return cat([g, milled(round_poly(np.array(w), .003, 2), -.0206, .0206, .0010).tint(TI)])


def g_rocker():
    """Upper link: from the bolt on the frame it runs forwards, then straight down to the swingarm. Two cheeks with a tall window, joined by a cross piece, all from one block; the front rail is bare metal."""
    a, b = U1, U2_; X = lambda *p: [(b[0] + x, y) for x, y in p]; w = .0152      # x from the lower bolt; w: front edge
    bar = np.array([(a[0] + .0070, a[1] + .0134), *X((.0136, .3022), (w, .2955), (w, b[1] - .0030), (.0070, b[1] - .0128), (-.0128, b[1] - .0050), (-.0134, .2290), (-.0122, .2390), (-.0122, .2885), (-.0170, .2960)), (a[0] - .0060, a[1] - .0132)]); o = blob([(poly2(bar)), (circ2(a, .0152), .006), (circ2(b, .0150), .006)], tol=.0006)
    h = round_poly(np.array(X((-.0086, .2395), (.0072, .2450), (.0072, .2955), (-.0086, .2915))), .0034, 2); g = pair(milled(o, *UK_Z, .0013, holes=[h], cut=(TI, EDGE)))
    rail = np.array([(a[0] + .0098, a[1] + .0092), *X((.0126, .3004), (w - .0015, .2949), (w - .0015, .2368), (.0081, .2342), (.0081, .2938), (.0070, .2966)), (a[0] + .0086, a[1] + .0022)]); r = milled(rail, UK_Z[1] - .0002, UK_Z[1] + .0006, .0004, back=False).tint(EDGE); return cat([g, pair(r), boxg((w - .0084, .0240, .0570), (b[0] + (.0082 + w - .0004) / 2, .2830, 0), None, .0022).tint(TI)])


def g_link_metal(): return pair(cat([bearing(L1, LK_Z[1], .0142), bearing(K, LK_Z[1], .0100)]))


def g_rocker_metal(): return pair(bearing(U1, UK_Z[1], .0122))


def g_arm_metal(): return pair(cat([bearing(L2, L2_Z + .0001, .0109, sink=.0036), bearing(U2_, ARM_Z[1] + .0002, .0114, sink=.0036)]))


# ======================================================================================================================
# Frame hardware
# ======================================================================================================================
def g_frame_seats():
    """In the colour of the frame: seats of the upper link, and the tongue between the cheeks of the lower link."""
    s = lathe([(.0136, .0120), (.0136, .0271), (.0129, .0278), (.0060, .0278)], 16, (*U1, 0), angle=30); o = blob([circ2(L1, .0168), (cap2(L1, v2(.0060, .0140), .0160, .0220), .010), (cap2(v2(.0060, .0300), v2(.0260, .0480), .0140, .0120), .012)], tol=.0009); return cat([pair(s), milled(o, -.0180, .0180, .0018)])


def g_frame_metal():
    """Bolt of the upper shock eye, through the post."""
    z = float(Front.get().W([M])[0]); return pair(cat([lathe([(.0076, z - .0030), (.0076, z + .0005), (.0069, z + .0011), (.0050, z + .0011)], 14, (*M, 0), angle=30).tint('#232427'), bolt((*M, z + .0005), (0, 0, 1), .0052, .0013, segs=10, tint='#3a3c41')]))


def _collar(): n = np.array([MD[1], -MD[0]]); return n if n[0] < 0 else -n              # backwards, square to the post


def g_collar_bolt(): p = MT + MD * .0050 - _collar() * .0244; return bolt((*p, .0072), (0, 0, 1), .0036, .0026, segs=9)


def g_frame_accent():
    """Seat clamp and headset rings."""
    n = _collar(); col = lathe([(.0188, -.0020), (.0206, -.0016), (.0212, -.0006), (.0212, .0096), (.0204, .0106), (.0158, .0106)], 25, (*MT, 0), (*MD, 0), angle=30); R3 = np.stack([[*n, 0], [*MD, 0], [0, 0, 1]], 1); ears = [boxg((.0105, .0098, .0058), (*(MT + MD * .0050 - n * .0236), s * .0043), R3, .0010) for s in (1, -1)]
    t0, t1 = B.T_HT0, B.T_HT1; hs = [lathe([(.0289, t0 + .0002), (.0299, t0 - .0004), (.0299, t0 - .0009), (.0291, t0 - .0015), (.0190, t0 - .0015)], 26, (*S0, 0), (*SU, 0), angle=30), lathe([(.0269, t1 - .0002), (.0281, t1 + .0009), (.0281, t1 + .0030), (.0262, t1 + .0042), (.0190, t1 + .0042)], 26, (*S0, 0), (*SU, 0), angle=30)]
    return cat([col, *ears, *hs])


def g_frame_black():
    """Cups of the bottom bracket, seat post."""
    cups = pair(lathe([(.0252, .0408), (.0252, .0440), (.0238, .0452), (.0208, .0479)], 21)); L = float(np.linalg.norm(CL - MT)); return cat([cups, lathe([(.0155, -.004), (.0155, L - .017), (.0150, L - .013), (0, L - .012)], 22, (*MT, 0), (*MD, 0))])


COVER = round_poly(np.array([(.4060, .5368), (.4440, .5712), (.4525, .5722), (.4592, .5660), (.4262, .5262)]), .0045, 2)      # black cover in the corner behind the head tube, where the cables go in


def on_skin(P, h, cham=.0010):
    """A plate that follows the side of the front triangle, h thick, for one side."""
    s = Front.get(); P = ccw(P); n = len(P); q = inset(P, cham); z = lambda a, d: np.c_[a, s.W(a) + d]; r = [z(P, -.0006), z(P, h - cham), z(q, h)]; V, F = fill([q], .016); top = Geo(np.c_[V, s.W(V) + h], F); top.normals(40); g = [out_of(top, (0, 0, 1))]
    for a, b in zip(r[:-1], r[1:]):
        i = np.arange(n); j = (i + 1) % n; V2 = np.vstack([a, b]); F2 = np.concatenate([np.stack([i, j, j + n], 1), np.stack([i, j + n, i + n], 1)]); f, _ = face_normals(V2, F2); m = V2[F2].mean(1) - [*P.mean(0), 0]; q2 = Geo(V2, F2 if (f[:, :2] * m[:, :2]).sum() > 0 else F2[:, ::-1].copy()); q2.normals(50); g.append(q2)
    return cat(g)


def g_cover():
    """The covers on both sides (matt plastic), two black screws in each, and the grommets of the inner cables on the right one -> [(material, Geo)]"""
    s = Front.get(); c = on_skin(COVER, .0030).tint('#1b1c1f'); b = cat([bolt((x, y, float(s.W([(x, y)])[0]) + .0028), s.nrm([(x, y)])[0], .0034, .0012, segs=8, tint='#4a4c51') for x, y in ((.4207, .5362), (.4492, .5653))]); g = []
    for x, y in PORTS: p = (x, y); n = s.nrm([p])[0]; k = n + np.array([.70, .60, 0]); g.append(lathe([(.0072, -.0030), (.0072, .0008), (.0062, .0024), (.0044, .0028), (.0034, .0012)], 12, (*p, float(s.W([p])[0]) + .0028), k / np.linalg.norm(k), angle=40).tint('#242527'))
    return [('Rubber', cat([pair(c), *g])), ('Metal', pair(b))]


def on_arm(p, side=1): return np.array([*p, side * float(Arm.get()[0].z([p])[0])])


def crown(x):
    """Middle of the upper edge of the left seat stay at x, and the direction out of it."""
    s = (U2_[0] - x) / -SSD[0]; p = SS(s, .0171); return np.array([*p, -float(Arm.get()[0].z([SS(s, 0.0)])[0]) + .0110]), np.array([*SSN, 0]) * (1 if SSN[1] > 0 else -1)


def g_swing_lines():
    """Shift cable and rear brake hose where they leave the swingarm."""
    sh = catm([(-.3585, .0040, .0740), (-.3680, .0040, .0860), (-.3840, .0025, .0945), (-.4150, -.0012, .0972), (-.4440, -.0040, .0988), *B.shift_loop()], 2)
    def port(path, sd):
        z = np.array([sd * float(Arm.get()[0].z([q[:2]])[0]) for q in path]); d = (path[:, 2] - z) * sd; i = int(np.argmax((d[:-1] < .0008) & (d[1:] >= .0008))); k = np.clip((.0008 - d[i]) / (d[i + 1] - d[i]), 0, 1); t = path[i + 1] - path[i]; n = np.array([0, 0, float(sd)]); return lathe([(.0064, -.0040), (.0064, .0008), (.0053, .0024), (.0026, .0030)], 12, path[i] + t * k, n + .45 * t / np.linalg.norm(t), angle=40)
    return cat([sweep(sh, .0024, 6, angle=100).tint('#18191b'), port(sh, 1).tint('#1f2022'), B.rear_line(-14, crown, -.2720, -.2540, -.2280)])


def g_guide(): return skid(keep=circ2(L2, .0194))


def g_chain_guides(): return slider(chain_circles(B.CAGE_DA))


# ---- rubber
def art_dtg():
    """The guards of this bike are plain: smooth satin rubber with one fine groove along the rim."""
    p = B.Art('dtg', '#1c1d1f', .60); y = np.abs(p.Y - p.H / 2); return p.ink(np.clip(.5 - (np.abs(y - GROOVE) - .0005) / .0008, 0, 1), '#121315', .75, z=-.0007)


GROOVE = .0225                                       # how far from the middle of the underside it lies


def rim_guard(c, s0, table, th=1.0, side=.92):
    """Moulded guard on an edge of the frame, from s0 along the chain c. table: (distance from s0, thickness) rows; the edge's own samples come on top. side: how much of the thickness is left where it ends on the side of the tube. It ends in a short bevel all around, a little under the skin."""
    P, T = Front.get().rows[id(c)]; t = np.array(table, float); L = t[-1, 0]; own = c.s[(c.s > s0 + t[1, 0] + .004) & (c.s < s0 + t[-2, 0] - .004)] - s0; sp = np.unique(np.r_[t[:, 0], own[np.abs(own[:, None] - t[:, 0]).min(1) > .004] if len(own) else []]); h = np.interp(sp, t[:, 0], t[:, 1]) * th
    at_ = lambda A: np.stack([np.interp(sp + s0, c.s, A[:, k]) for k in range(A.shape[1])], 1); n_ = unit(at_(c.N)); row = lambda A, j: at_(A[:, j]); X = []; W = []
    for j, f, w in ((0, 0, 1), (2, 0, 1), (4, 0, side), (4, .30, 0)): p = row(P, j) * (1 - f) + row(P, 6) * f; q = unit(row(T, j)); X.append(np.c_[at_(c.P) + n_ * p[:, :1], p[:, 1]]); W.append((np.c_[-n_ * q[:, 1:], q[:, :1]], w))
    Y = []
    for x, (m, w) in zip(X, W): m = m * np.where((m[:, :2] * n_).sum(1, keepdims=True) > 0, -1, 1); d = np.where((sp < 1e-9) | (sp > L - 1e-9) | (w == 0), -.0009, h * w); Y.append(x + m * d[:, None])
    Y = np.stack(Y, 1); Y[:, 0, 2] = 0; return guard_mesh(Y, sp)


def g_dt_guard():
    """Moulded guard from the bottom bracket up the flat foot of the down tube."""
    Front.get(); c = Front.back; a = np.degrees(np.arctan2(c.P[:, 1] - BC[1], c.P[:, 0] - BC[0])) % 360; k = np.flatnonzero((a > 212) & (a < 330) & (np.linalg.norm(c.P - BC, axis=1) < BR + .002)); s0 = c.s[k[0]]; r = np.flatnonzero((c.s > s0) & (c.P[:, 0] > .1770)); i = r[0]; e = np.interp(.1770, c.P[[i - 1, i], 0], c.s[[i - 1, i]]) - s0
    return rim_guard(c, s0, [(0, 0), (.004, .0046), (e - .045, .0050), (e - .007, .0068), (e, 0)])


def g_shuttle():
    """Pad on the down tube below the name, where the bike hangs over a tailgate and the fork could knock; it grows towards the top."""
    c = (Front.get(), Front.back)[1]; d = (c.P - DP(0, 0)) @ DD; e = (c.P - DP(0, 0)) @ DN; k = np.flatnonzero((d > .2) & (d < .6) & (np.abs(e) < .003)); s0 = np.interp(.402, d[k], c.s[k]); return rim_guard(c, s0, [(0, 0), (.010, .0036), (.040, .0060), (.128, .0074), (.150, .0074), (.163, .0038), (.169, 0)], side=.52)


def guard_mesh(Y, s_):
    """Both halves of a guard from the rows of one."""
    n, m = Y.shape[:2]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y[n // 2], axis=0), axis=1))]; Y = np.concatenate([Y[:, ::-1] * [1, 1, -1], Y[:, 1:]], 1); u = s_ / .362; v = np.r_[-L[::-1], L[1:]] / .104 + .5; uv = B.atlas_uv('dtg', np.clip(u, 0, 1)[:, None] * np.ones(2 * m - 1), np.clip(v, 0, 1)[None] * np.ones((n, 1))); g = grid(Y, uv=uv, angle=42)
    f, ar = face_normals(g.V, g.F); mid = g.V[g.F].mean(1); c = Front.back; d = c.P[np.argmin(((mid[:, None, :2] - c.P[None]) ** 2).sum(-1), 1)]; q = np.c_[mid[:, :2] - d, mid[:, 2] * .3]; inn = c.N[np.argmin(((mid[:, None, :2] - c.P[None]) ** 2).sum(-1), 1)]
    if (f[:, :2] * -inn * ar[:, None]).sum() < 0: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy(); g.N = None; g.normals(42)
    return g


def g_stay_guard():
    """Black cover around the right chain stay against the beating chain, cut off at a slant at both ends; its ribs come from the patch 'stay'."""
    x0, x1, q, sl = -.3800, -.1120, .0030, .55; s = Arm.get()[0]; xs = np.r_[x0, x0 + .0016, np.linspace(x0 + .034, x1 - .034, 7), x1 - .0016, x1]; cols = []      # a short steep bevel at both ends: a flat one would meet the skin in a ragged line
    for i, x in enumerate(xs):
        row = []; end = i in (0, len(xs) - 1); ym = (CST + CSB(x)) / 2
        for h, w, k in ((CST - .0120, -1, 0), (CST - .0050, -1, .8), (CST, -.5, 1), (CST, .4, 1), (CST - .0085, 2, .9), (ym, 2, 1.1), (CSB(x) + .0085, 2, .9), (CSB(x), .4, 1), (CSB(x), -.5, 1), (CSB(x) + .0050, -1, .8), (CSB(x) + .0120, -1, 0)):
            y = h; X = x + sl * (y - ym); p = np.array([X, y]); z0, hh = float(zm(p)[0]), float(zh(p)[0]); d = -.0012 if end else q * k - .0002
            if w == -1: row.append((X, y, z0 - hh - d))
            elif w == 2: row.append((X, y, float(s.z([p])[0]) + d))
            else: h = y + (d if y > ym else -d); row.append((x + sl * (h - ym), h, z0 + hh * w))
        cols.append(row)
    Y = np.array(cols); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y[len(Y) // 2], axis=0), axis=1))]; u = (xs - x0) / .292; g = grid(Y, uv=B.atlas_uv('stay', np.clip(u, 0, 1)[:, None] * np.ones(len(L)), np.clip(L / max(L[-1], .072), 0, 1)[None] * np.ones((len(u), 1))), angle=42); n, a = face_normals(g.V, g.F); m = g.V[g.F].mean(1); c = np.c_[m[:, 0], np.interp(m[:, 0], [x0, x1], [(CST + CSB(x0)) / 2, (CST + CSB(x1)) / 2]), zm(m[:, :2])]
    if (n * (m - c) * a[:, None]).sum() < 0: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy(); g.N = None; g.normals(42)
    return g


# ======================================================================================================================
# Livery
# ======================================================================================================================
NAME = logo('YAMAN', h=.0205, sx=1.86, slant=.30, gap=.17); NAME_S, NAME_E = .4900, .0106      # the name on the down tube: middle along it, foot above its lower edge; it stays on the flat of the side, clear of the guard and of the rounded edges
MARK, MARK_S, MARK_H = 'DH 200', .1120, .0072         # small mark on the seat stay: its middle, height of the letters


def design(tag, ink):
    """One colour for the whole frame. The name runs large along the down tube, from the post to the head tube, a small mark sits on the seat stay."""
    x, y = ink.x, ink.y; R = ink.z > 0
    if tag == 'mark':
        s, e = (x - U2_[0]) * SSD[0] + (y - U2_[1]) * SSD[1], (x - U2_[0]) * SSN[0] + (y - U2_[1]) * SSN[1]; k = dict(sx=1.25, slant=.30); w = strokes(MARK, MARK_H, **k)[1]; return ink.text(3, np.where(R, MARK_S + w / 2 - s, s - MARK_S + w / 2), e + .0036, MARK, MARK_H, .25, **k)
    o = DP(0, 0); s, e = (x - o[0]) * DD[0] + (y - o[1]) * DD[1], (x - o[0]) * DN[0] + (y - o[1]) * DN[1]; w = NAME[2]; u = np.where(R, s - NAME_S + w / 2, NAME_S + w / 2 - s); ink.put(3, ink.poly(u, e - NAME_E, NAME[0] + NAME[1]))


def reach(g, o, d, n, s0, s1, e0, e1):
    """Which triangles reach into the box s0..s1 along d and e0..e1 along n."""
    q = g.V[g.F][..., :2] - o; s, e = q @ d, q @ n; return (s.min(1) < s1) & (s.max(1) > s0) & (e.min(1) < e1) & (e.max(1) > e0)


def pick(g, m): return Geo(g.V, g.F[m], g.N[m], None if g.UV is None else g.UV[m])


LEAN = math.tan(math.radians(4.8))


def lean(g, tag, chains, rows):
    """The varnish of the sides mirrors the floor and not the windows, with a line of light only along the upper edges: the shading normals of the sides look down a little; along lower edges the rounding takes that up, along upper ones it stays a clear crease."""
    n = g.N.copy(); w = np.ones(n.shape[:2])
    if tag != 'side':
        from scipy.spatial import cKDTree; G = np.vstack([c.P + c.N * rows[id(c)][0][:, -1, :1] for c in chains]); up = np.concatenate([c.N[:, 1] for c in chains]); d, i = cKDTree(G).query(g.V[g.F][..., :2]); w = np.where((d < 2e-5) & (np.abs(n[..., 2]) > .8), np.clip((up[i] - .1) / .5, 0, 1), 0)
    n[..., 1] -= LEAN * w * np.abs(n[..., 2]); return Geo(g.V, g.F, unit(n), g.UV)


def painted():
    """Everything that wears the livery -> {node: Geo}, mask. Only the faces with letters get a field on the picture, all others point to the plain colour."""
    c = Canvas(1024, run=16.0); m = lambda g: (g, g.mirror_z()); o = DP(0, 0); w = NAME[2] / 2 + .006; cut_ = NAME_S - NAME[2] * .10
    for g, tag in Front.get().pieces():
        g = lean(g, tag, (Front.nose, Front.top, Front.back, Front.hole, Front.slot), Front.get().rows)
        k = reach(g, o, DD, DN, NAME_S - w, NAME_S + w, NAME_E - .001, NAME_E + .0215) if len(g.F) else np.zeros(0, bool); k &= (g.V[g.F][..., :2].mean(1) - o) @ DN < WH
        for q in m(g):
            if (~k).any(): c.solid('Frame', pick(q, ~k))
            half = (q.V[q.F][..., :2].mean(1) - o) @ DD < cut_
            for h in (k & half, k & ~half):
                if h.any(): p = pick(q, h); X = p.V[p.F][..., :2] - o; c.add('Frame', p, np.stack([X @ DD, X @ DN], -1) if tag == 'side' else p.UV, 'name')
    c.solid('Frame', cat([Geo(g.V, g.F, g.N) for g in (g_socket(), g_frame_seats())]))
    for i, s in enumerate(Arm.get()):
        for g, tag in s.pieces():
            g = lean(g, tag, ARM_LINES, s.rows) if not i else g
            k = reach(g, U2_, SSD, SSN, MARK_S - .024, MARK_S + .024, -.0040, .0040) if tag == 'side' and not i else np.zeros(len(g.F), bool)
            for q in m(g):
                c.solid('Swingarm', pick(q, ~k))
                if k.any(): p = pick(q, k); X = p.V[p.F][..., :2] - U2_; c.add('Swingarm', p, np.stack([X @ SSD, X @ SSN], -1), 'mark')
    c.solid('Swingarm', cat([Geo(g.V, g.F, g.N) for g in (g_bridge(), B.g_dropouts())])); return c.finish(design)


# ======================================================================================================================
# Assembly
# ======================================================================================================================
MASK = {}


def p_frame():
    g, MASK['m'] = painted(); MASK['arm'] = g['Swingarm']
    yield 'Frame', 'PAINT_Frame', g['Frame']
    yield 'Frame', 'Metal', g_frame_metal()
    yield 'Frame', 'PAINT_Accent', g_frame_accent()
    yield 'Frame', 'Black', g_frame_black().tint(B.BLK)
    for m, g in g_cover(): yield 'Frame', m, g


def p_swing():
    if 'arm' in MASK: yield 'Swingarm', 'PAINT_Frame', MASK['arm']
    yield 'Swingarm', 'Satin', B.g_brake_bracket().tint(B.BLK)
    yield 'Swingarm', 'Metal', cat([B.g_dropout_bolts(), B.g_bracket_bolts(), g_arm_metal()])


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
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_shuttle()])
    yield 'Swingarm', 'Rubber', cat([g_stay_guard(), g_fender().tint('#1c1d20')])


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
    own_atlas(dtg=((.362, .104, 2200), art_dtg)); adopt()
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
    base, orm, nor, alpha = atlas_images(); tex['Parts'] = tex['Rotor'] = {BC_: B.save_color(base, f('Parts'), 92, alpha), 'metallicRoughnessTexture': B.save_steps(orm, f('Parts_orm'), 3), 'normalTexture': B.save_steps(nor, f('Parts_normal'), 4, 128)}
    if any(k[1] == 'Plate' for k in bucket):
        from PIL import Image
        Image.fromarray(np.round(B.plate_image() * 255).astype(np.uint8), 'RGBA').save(f('Plate'), lossless=True, quality=100, method=6, exact=True); tex['Plate'] = {BC_: f('Plate')}
    for k in sorted(bucket): print('   ', k, bucket[k].tris)
    B.write_glb(a.out, bucket, tex, B.chain_instances() if 'drivetrain' in a.parts else None); slim(os.path.join(B.ROOT, a.out)); print('    textures KB:', {os.path.basename(v)[:-5]: os.path.getsize(v) // 1024 for t in tex.values() for v in t.values()})


if __name__ == '__main__': main()
