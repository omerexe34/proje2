"""BORAN, the park and race bike of welded aluminium with a high pivot and an idler -> assets/models/bike_dh.glb

    PY=python3      # 3.13 with tools/bake/requirements.txt
    $PY tools/blender/bike_dh.py                     # everything; --fast, --warm, --parts and --out as in bike.py
    $PY tools/blender/bike_dh.py --kin               # table of the rear suspension
    $PY tools/blender/bike_dh.py --check             # do parts touch anywhere in the travel?

Fork, wheels, drivetrain, brakes, bar, saddle, the atlas and the writer come from bike.py, the way of modelling from frame_kit.py. The pivots are the ones of
bike.py: the arm turns about P high above the bottom bracket, the chain runs over the idler on P; the link T-S turns the rocker about R, which presses the shock U-M.

Frame      Hydroformed tubes with flat faces, lofted (Tube) and simply run into each other; where they meet lies a weld of single scales (bead()). The junction of
           seat tube, down tube and main pivot is one milled block, the head tube a turned part, gussets behind the head tube and at the mast.
Swingarm   A milled yoke on either side carries main pivot and link; box-section stays, a bridge in front of the tyre, milled dropouts, all welded.
"""
import os, sys, math, argparse
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'): os.environ.setdefault(_k, '2')
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bike as B
import bkit
import frame_kit as FK
from frame_kit import *
from bike import A, FA, S0, SU, SF, Q, P, T, S, R, U, M, log

v2 = lambda *p: np.array(p, float)
pol = lambda *p: poly2(ccw(p))
TRAVEL = .200
HT = lambda t, w=0.: S0 + SU * t + SF * w


def rot2(q, o, a): c, s = math.cos(a), math.sin(a); d = np.asarray(q) - o; return np.array([o[0] + c * d[0] - s * d[1], o[1] + s * d[0] + c * d[1]])


def kin(rear):
    """Pose in which the rear axle has risen by `rear`: angles of arm, link and rocker, moved points."""
    L = np.hypot(*(A - P)); an = lambda a, b: math.atan2(b[1] - a[1], b[0] - a[0]); wr = lambda x: (x + math.pi) % (2 * math.pi) - math.pi; th = math.asin((A[1] - P[1]) / L) - math.asin((A[1] + rear - P[1]) / L); t = rot2(T, P, th); d = t - R; D = np.hypot(*d); rs, ls = np.hypot(*(S - R)), np.hypot(*(S - T)); a = (D * D + rs * rs - ls * ls) / (2 * D)
    h = np.sign((T[0] - R[0]) * (S[1] - R[1]) - (T[1] - R[1]) * (S[0] - R[0])) * math.sqrt(max(0, rs * rs - a * a)); s = R + (a * d + h * np.array([-d[1], d[0]])) / D; ro = wr(an(R, s) - an(R, S)); u = rot2(U, R, ro); return dict(th=th, t=t, s=s, ro=ro, li=wr(an(t, s) - an(T, S)), u=u, sh=wr(an(u, M) - an(U, M)), len=float(np.hypot(*(u - M))), ax=rot2(A, P, th))


def kin_table():
    t = np.linspace(0, TRAVEL, 21); r = [kin(x) for x in t]; s = np.array([q['len'] for q in r]); lr = 1 / -np.gradient(s, t); d = math.degrees; print(' travel  leverage  shock   axle x    arm   rocker   link  shock angle')
    for x, q, l in zip(t, r, lr): print(f"{x * 1000:6.0f}  {l:7.2f}  {q['len'] * 1000:6.1f}  {q['ax'][0] * 1000:7.1f}  {d(q['th']):6.1f}  {d(q['ro']):6.1f}  {d(q['li']):6.1f}  {d(q['sh']):6.1f}")
    print(f'stroke {1000 * (s[0] - s[-1]):.1f} mm, eye to eye {1000 * s[0]:.1f} mm, chain {B.N_LINKS} links')


# ======================================================================================================================
# Tubes of the front triangle. Section: up, down, half width at the upper and lower corner, corner radii, bulge of top, bottom, sides
# ======================================================================================================================
DA = v2(.1101, .0817); DD = unit(HT(.6290) - DA); DN = left(DD); DP = lambda s, h=0.: DA + DD * s + DN * h; DL = float(np.linalg.norm(HT(.6290) - DA))       # down tube: straight from the head tube to DA, then it bends to the bottom bracket
SHIFT = v2(.0112, 0); SA = v2(-.1315, .3960) + SHIFT; SD = unit(P + SHIFT - SA); SN = -left(SD) if left(SD)[0] < 0 else left(SD); SP = lambda s, h=0.: SA + SD * s + SN * h                       # seat tube: s down, h forwards; it stands 11 mm further forward than the one of bike.py, so that the tyre passes behind it at full travel
TA, TB = HT(.6545), SP(.050); TD = unit(TB - TA); TN = left(TD) if left(TD)[1] > 0 else -left(TD); TP = lambda s, h=0.: TA + TD * s + TN * h; TL = float(np.linalg.norm(TB - TA))      # top tube: s backwards


def t_down(): return Tube([(-.0040, -.0040, 0, (.0270, .0300, .0350, .0350, .011, .013, .001, .001, .0006)), (.0520, .0330, 0, (.0290, .0325, .0350, .0355, .010, .013, .001, .001, .0006)), (*DP(0), 0, (.0315, .0335, .0335, .0350, .0095, .013, .001, .001, .0008)), (*DP(.10), 0, (.0325, .0335, .0310, .0340, .0090, .013, .001, .0012, .0010)), (*DP(.25), 0, (.0330, .0335, .0275, .0325, .0085, .013, .001, .0012, .0012)), (*DP(.42), 0, (.0345, .0345, .0250, .0300, .0085, .013, .001, .0012, .0012)), (*DP(.468), 0, (.0355, .0330, .0243, .0284, .0088, .013, .001, .0012, .0012)), (*DP(.514), 0, (.0364, .0268, .0238, .0270, .0090, .013, .001, .001, .0010)), (*DP(.562), 0, (.0374, .0184, .0234, .0260, .0090, .0120, .001, .001, .0010)), (*DP(DL), 0, (.0380, .0162, .0232, .0255, .0090, .0110, .001, .001, .0010))], n=(2, 2, 1, 1, 1, 1, 2, 2, 1))


def t_top(): return Tube([(*TP(0), 0, (.0270, .0300, .0228, .0205, .0085, .0100, .001, .001, .0008)), (*TP(.06), 0, (.0250, .0285, .0226, .0200, .0080, .0100, .001, .001, .0008)), (*TP(.22), 0, (.0205, .0225, .0215, .0190, .0070, .0095, .001, .001, .0008)), (*TP(.42), 0, (.0180, .0195, .0200, .0180, .0065, .0090, .001, .001, .0008)), (*TP(TL - .07), 0, (.0170, .0185, .0185, .0172, .0065, .0090, .001, .001, .0008)), (*TP(TL), 0, (.0168, .0182, .0178, .0168, .0065, .0090, .001, .001, .0008))], n=2)


def t_seat(): c = lambda r: (r, r, r, r, r * .985, r * .985, 0, 0, 0); return Tube([(*SP(0), 0, c(.0186)), (*SP(.045), 0, c(.0187)), (*SP(.085), 0, (.0192, .0192, .0190, .0190, .0150, .0150, .0002, .0002, .0002)), (*SP(.125), 0, (.0200, .0210, .0212, .0212, .0100, .0100, .0008, .0008, .0008)), (*SP(.170), 0, (.0196, .0225, .0232, .0232, .0090, .0090, .0008, .0008, .0008)), (*SP(.232), 0, (.0205, .0235, .0240, .0240, .0090, .0090, .0008, .0008, .0008))], n=2)      # flat in front: the spring of the shock passes 2 mm away


def head():
    """Turned head tube with a ring at either end."""
    return lathe([(.0296, .5870), (.0302, .5876), (.0302, .5945), (.0296, .5953), (.0284, .5960), (.0272, .6120), (.0264, .6400), (.0264, .6600), (.0273, .6805), (.0284, .6812), (.0289, .6818), (.0289, .6893), (.0283, .6900)], 26, (*S0, 0), (*SU, 0), angle=30)


BLK_Z = .0288


BLK = [(pol(SP(.196, .0215), SP(.196, -.0250), SP(.255, -.0262), SP(.255, .0225)), 0), (circ2(P, .0300), .014), (cap2(P + v2(.004, -.03), v2(.002, .004), .0225, .0262), .020), (cap2(v2(.016, .024), v2(.078, .060), .024, .022), .030)]


def block_outline():
    """Junction of seat tube, main pivot, bottom bracket and down tube, seen from the side."""
    return blob(BLK, tol=.0008)


def g_block():
    """Milled from solid: pockets with a rib between them, a raised seat for the bearing of the main pivot."""
    f = U2(BLK[0][0], *BLK[1:]); pk = lambda *q: blob([(lambda x, y: B.smax(pol(*q)(x, y) - .0040, f(x, y) + .0056, .004), 0)], tol=.0005)      # a rim of 5 mm stays everywhere
    a, b, c = pk((-.0040, .1120), (-.0060, .0560), (.0250, .0800)), pk((.0090, .0475), (.0320, .0700), (.0600, .0660), (.0400, .0380)), pk(SP(.206, .0150), SP(.206, -.0150), SP(.226, -.0150), SP(.226, .0150)); k = [(a, .0060), (b, .0060), (c, .0024)]
    ring = lathe([(.0278, BLK_Z - .001), (.0278, .0312), (.0270, .0320), (.0180, .0320)], 28, (*P, 0), angle=30); return cat([milled(block_outline(), -BLK_Z, BLK_Z, .0024, pockets=k, back_pockets=k, gap=.019), pair(ring)])


def g_foot():
    """Lid on the lower end of the down tube: behind the bottom bracket one would look into it."""
    t = t_down(); P0 = t.P[0]; m = len(P0); V = np.vstack([P0, P0.mean(0)]); F = np.array([(j, (j + 1) % m, m) for j in range(m)]); n, _ = face_normals(V, F); F = F if n.mean(0) @ t.T[0] < 0 else F[:, ::-1]; return Geo(V, F, np.tile(-t.T[0], (m, 3, 1)))


def g_shell(): return cat([pair(lathe([(.0268, .0), (.0268, .0352), (.0290, .0364), (.0290, .0408), (.0284, .0415), (.0240, .0415)], 21, angle=30)), g_foot()])


def ear_outline(): return blob([circ2(M, .0140), (cap2(M + v2(-.006, -.006), DP(-.040, .0240), .0120, .0100), .006), (cap2(M + v2(.004, -.006), DP(.010, .0240), .0110, .0100), .010)], tol=.0008)


def g_ears(): return pair(milled(ear_outline(), .0136, .0224, .0014))


C_HT = cross_ = None


def x2(p, d, q, e): m = np.array([d, -e]).T; return p + d * np.linalg.solve(m, q - p)[0]


C_HT = x2(TP(.05, -.0285), unit(TP(.12, -.0262) - TP(.05, -.0285)), DP(DL - .09, .0355), unit(DP(DL - .02, .0372) - DP(DL - .09, .0355)))                    # where the lower face of the top tube meets the upper face of the down tube
C_ST = x2(TP(TL - .06, .0170), TD, SP(.02, .0187), SD)                      # and the upper face of the top tube the seat tube


def web(c, a, b, na, nb, pull, n=15):
    """Outline of a gusset in the corner c between two tubes: its free edge leaves both of them, at a and b, in their own direction. na, nb: outwards from the tubes."""
    a, b = a - na * .0030, b - nb * .0030; k = c + unit((a + b) / 2 - c) * pull; t = np.linspace(-1, 1, n)[:, None]; t = .5 + .5 * np.sign(t) * np.abs(t) ** 1.5; return ccw(np.vstack([[c - unit((a + b) / 2 - c) * .006], (1 - t) ** 2 * a + 2 * t * (1 - t) * k + t * t * b]))


def g_gussets():
    """Plates behind the head tube and at the mast, hollowed out on both sides."""
    o = web(C_HT, C_HT + TD * .118, C_HT - DD * .118, -TN, DN, .018); q = [C_HT + unit(TD - DD) * d + left(unit(TD - DD)) * h for d, h in ((.022, 0), (.060, -.0098), (.0575, 0), (.060, .0098))]; pk = blob([(lambda x, y: poly2(ccw(q))(x, y) - .0024, 0)], tol=.0003); g = milled(o, -.0056, .0056, .0014, pockets=[(pk, .0022)], back_pockets=[(pk, .0022)])
    return cat([g, milled(web(C_ST, C_ST - TD * .066, C_ST - SD * .027, TN, SN, .010, 9), -.0050, .0050, .0010)])


# ======================================================================================================================
# Swingarm
# ======================================================================================================================
CS_ROWS = [(-.0560, .1330, .0428, .0200, .0088), (-.0800, .1236, .0442, .0198, .0091), (-.1200, .1080, .0466, .0195, .0095), (-.1700, .0897, .0496, .0190, .0098), (-.2300, .0693, .0552, .0182, .0100), (-.3000, .0476, .0694, .0172, .0096), (-.3420, .0353, .0776, .0166, .0090), (-.3850, .0238, .0828, .0160, .0085), (-.4200, .0150, .0850, .0158, .0080)]      # it swings outwards before the rotor (100 mm round the axle, outer face at z .064)
SS_ROWS = [(-.1520, .2325, .0432, .0128, .0062), (-.1850, .2070, .0456, .0128, .0074), (-.2250, .1762, .0504, .0126, .0082), (-.2750, .1376, .0582, .0124, .0084), (-.3250, .0990, .0700, .0122, .0082), (-.3650, .0680, .0786, .0122, .0078), (-.4100, .0332, .0844, .0124, .0074)]
YK_Z = (.0372, .0470)                                 # milled yoke, from / to
BRG = (17.4, .3836)


def stay(rows, r, n=2, k=2): return Tube([(x, y, z, (h, h, w, w, r, r, .0005, .0005, .0005)) for x, y, z, h, w in rows], n=n, k=k)


def arc(th, r): a = math.radians(th); return np.array([A[0] + r * math.cos(a), A[1] + r * math.sin(a)])


def seat(rows, i, half, back, fore):
    """Rectangle around the front end of a stay: from `fore` metres before to `back` metres behind its first station."""
    a, b = v2(*rows[0][:2]), v2(*rows[i][:2]); d = unit(b - a); n = left(d); p, q = a - d * fore, a + d * back; return p + n * half, q + n * half, q - n * half, p - n * half


CS_S, SS_S = seat(CS_ROWS, 1, .0212, .034, .006), seat(SS_ROWS, 1, .0140, .022, .012)      # seats of the stays: outlines


YOKE = [circ2(P, .0262), (cap2(P, v2(-.0600, .1315), .0232, .0200), .010), (pol(*CS_S), .008), (circ2(T, .0142), .004), (pol(*SS_S), .010), (cap2(v2(-.0900, .1280), v2(-.1420, .2220), .0110, .0100), .018), (cap2(P + v2(-.012, .012), T + v2(.004, -.004), .0085, .0085), .016)]


def yoke_outline(): return blob(YOKE, tol=.0008)


YWIN = lambda x, y: pol((-.0610, .1650), (-.0890, .1535), (-.1125, .1985))(x, y) - .0062      # window between the two arms


def yoke_pocket(x, y):
    """The two arms are hollowed out to an I-section; bearing, link and the seats of the stays stay thick."""
    m = B.smax; d = m(m(U2(YOKE[0], *YOKE[1:])(x, y) + .0052, .0046 - YWIN(x, y), .003), .0290 - np.hypot(x - P[0], y - P[1]), .003); d = m(m(d, .0160 - np.hypot(x - T[0], y - T[1]), .003), y * 0 + .1370 - y, .004)
    for q in (CS_S, SS_S): d = m(d, .0030 - pol(*q)(x, y), .003)
    return d


def g_yoke():
    """Milled plate with a window between its two arms; the ends are thick where the stays are welded on."""
    w = blob([YWIN], tol=.0005); g = milled(yoke_outline(), *YK_Z, .0014, holes=[w], pockets=[(blob([yoke_pocket], tol=.0006), .0026)], gap=.018); c, e = CS_ROWS[0], SS_ROWS[0]
    ends = [milled(round_poly(np.array(CS_S), .0050, 2), c[2] - c[4] - .0004, c[2] + c[4] + .0004, .0016), milled(round_poly(np.array(SS_S), .0045, 2), e[2] - e[4] - .0004, min(e[2] + e[4] + .0004, .0486), .0014)]
    hub = lathe([(.0262, .0376), (.0262, .0334), (.0254, .0326), (.0200, .0326)], 30, (*P, 0), angle=30); return cat([g, hub, *ends])


def g_bridge():
    th, r = BRG; n = arc(th, 1) - A; t = v2(-n[1], n[0]); rows = [(*arc(th, r), z, (.0078, .0078, .0200, .0200, .0045, .0045, .0004, .0004, 0)) for z in (-.0400, 0, .0400)]; return Tube(rows, 1, lat=(*t, 0), k=2)


DRP_Z = (.0786, .0936)


def drop_outline(right=True):
    """Dropout: axle eye, seats for both stays; on the right the hanger hides behind it."""
    a, b = v2(-.3960, .0212), v2(-.3985, .0422); return blob([circ2(A, .0218), (cap2(A, a, .0160, .0150), .008), (cap2(A, b, .0150, .0128), .010)], tol=.0005)


def g_dropouts():
    pk = blob([(lambda x, y: poly2([(-.4180, .0135), (-.4010, .0190), (-.4030, .0365)])(x, y) - .0030, 0)], tol=.0003); return milled(drop_outline(), *DRP_Z, .0014, pockets=[(pk, .0035)])


# ======================================================================================================================
# Welds
# ======================================================================================================================
def seam(o, d, solid, far=.2):
    """Points where rays from o (n,3) along d hit a solid."""
    h, _ = solid.ray(o, np.broadcast_to(np.asarray(d, float), np.shape(o)), far); k = ~np.isnan(h[:, 0]); return h[k], k


def run(p0, p1, z, n=40): t = np.linspace(0, 1, n)[:, None]; q = np.asarray(p0) * (1 - t) + np.asarray(p1) * t; return np.c_[q, np.full(n, z)]


def plate_weld(p0, p1, away, z, solid, w=.0040, pitch=.0041, lift=.004):
    """Weld at the foot of a plate that stands on a tube: from p0 to p1 (side view, inside the tube), away: direction out of the tube, z: face of the plate."""
    out = []
    for sg in (1, -1):
        o = run(np.asarray(p0) + away * lift, np.asarray(p1) + away * lift, sg * (z + .0002)); h, _ = seam(o + np.r_[away, 0] * .03, np.r_[-away, 0], solid)
        if len(h) > 3: out.append(bead(h, np.tile(np.r_[away, 0], (len(h), 1)), np.tile([0, 0, float(sg)], (len(h), 1)), solid, w=w, h=.0012, pitch=pitch, closed=False, seg=2))
    return out


class Frame:
    """All pieces of the front triangle and of the arm, made once: tubes, milled parts, welds."""
    _f = _s = None

    @classmethod
    def front(c, seg=2):
        if c._f is None:
            dt, tt, st = t_down(), t_top(), t_seat(); g = dict(dt=dt.geo(), tt=tt.geo(), st=st.geo(), ht=head(), block=g_block(), shell=g_shell(), ears=g_ears(), gus=g_gussets()); sol = {k: Solid(v) for k, v in g.items()}; W = []; add = lambda tube, k, end, **q: W.append(bead(*meet(tube, sol[k], end), sol[k], seg=seg, **q))
            add(dt, 'ht', 1, w=.0058, wb=.0056, h=.0015, pitch=.0043); add(tt, 'ht', 1 if np.linalg.norm(tt.X[-1][:2] - TA) < .05 else 0, w=.0054, wb=.0052, h=.0014, pitch=.0043); add(tt, 'st', 0 if np.linalg.norm(tt.X[0][:2] - TB) < .05 else 1, w=.0048, h=.0013); add(st, 'block', 1, w=.0050, wb=.0030, h=.0014)
            a = DN; W += plate_weld(DP(-.060, .015), DP(.018, .015), a, BLK_Z, sol['dt']); W += plate_weld(DP(-.012, .015), DP(.026, .015), a, .0224, sol['dt'], w=.0036); c1 = C_HT
            W += plate_weld(c1 + TD * .004, c1 + TD * .100, -TN, .0058, sol['tt'], w=.0034); W += plate_weld(c1 - DD * .004, c1 - DD * .100, DN, .0058, sol['dt'], w=.0034); W += plate_weld(C_ST - TD * .004, C_ST - TD * .052, TN, .0050, sol['tt'], w=.0030)
            c._f = g, cat(W), sol, (dt, tt, st)
        return c._f

    @classmethod
    def arm(c, seg=2):
        if c._s is None:
            cs, ss, br = stay(CS_ROWS, .0048), stay(SS_ROWS, .0042), g_bridge(); g = dict(cs=cs.geo(), ss=ss.geo(), yoke=g_yoke(), drop=g_dropouts()); sol = {k: Solid(v) for k, v in g.items()}; W = []; add = lambda tube, k, end, **q: W.append(bead(*meet(tube, sol[k], end), sol[k], seg=seg, **q))
            add(cs, 'yoke', 0, w=.0046, wb=.0028, h=.0013); add(cs, 'drop', 1, w=.0044, wb=.0032, h=.0012); add(ss, 'yoke', 0, w=.0042, wb=.0026, h=.0012); add(ss, 'drop', 1, w=.0040, wb=.0030, h=.0012); add(br, 'yoke', 1, w=.0044, h=.0013, pitch=.0040); W = cat(W); W = pick_tris(W, W.N.mean(1)[:, 2] > -.60); c._s = g, W, sol, (cs, ss, br)            # nobody sees the welds towards the tyre
        return c._s


# ======================================================================================================================
# Links, pivots, hardware
# ======================================================================================================================
RK_Z, DB_Z = (.0280, .0352), (.0490, .0572)


def bearing(p, z, r, bolt_r=None, cap='#c9ccd1', shell='#8d9196', h=.0018):
    """Pivot seen from the right: ground outer ring, dark seal, bolt head with a hexagon. z: face it sits on."""
    b = bolt_r or r * .60; n_ = 16 if r > .0110 else 14; a = lathe([(r, z - .0006), (r, z + .0005), (r - .0006, z + .0011), (r * .83, z + .0011)], n_, (*p, 0), angle=30).tint(shell); s = lathe([(r * .84, z + .0006), (b * .9, z + .0004)], n_, (*p, 0)).tint('#17181a'); return cat([a, s, bolt((*p, z + .0002), (0, 0, 1), b, h, hexr=b * .52, segs=10 if r > .0110 else 8, tint=cap)])


def g_rocker():
    """Two milled plates between the frame pivot R, the link S and the shock U, with a window and pockets along the edges."""
    C = (R + S + U) / 3; o = blob([poly2([R, S, U]), (circ2(R, .0186), .016), (circ2(S, .0128), .014), (circ2(U, .0148), .014)], tol=.0006); w = blob([(lambda x, y: poly2([C + (q - C) * k for q, k in ((R, .10), (S, .40), (U, .36))])(x, y) - .0040, 0)], tol=.0005); boss = lathe([(.0118, .0344), (.0118, .0474), (.0108, .0482), (.0060, .0482)], 18, (*S, 0), angle=30); a, b = cut_apart(milled(o, *RK_Z, .0013, holes=[w])); return pair(cat([a, boss])), pair(b)


def g_dogbone():
    o = blob([cap2(T, S, .0078, .0078), (circ2(T, .0118), .009), (circ2(S, .0118), .009)], tol=.0006); return pair(milled(o, *DB_Z, .0010, cut=('#33353a', '#c9ccd1')))


def g_rocker_metal(): return pair(cat([bearing(R, RK_Z[1], .0150), bearing(U, RK_Z[1], .0112)]))


def g_link_metal(): return pair(cat([bearing(T, DB_Z[1], .0092), bearing(S, DB_Z[1], .0092)]))


def g_frame_metal():
    """Lower eye of the shock, left side of the main axle."""
    return cat([pair(bearing(M, .0224, .0102)), bolt((*P, -.0522), (0, 0, -1), .0105, .0030, segs=14, tint='#c9ccd1')])


def g_frame_accent():
    """Covers of the main pivot, headset cups, seat clamp."""
    pvl = lathe([(.0240, -.0474), (.0240, -.0500), (.0232, -.0508), (.0202, -.0508), (.0194, -.0500), (.0145, -.0500), (.0138, -.0514), (.0100, -.0514)], 22, (*P, 0), angle=30)
    ax = -SD; col = lathe([(.0188, -.0125), (.0207, -.0118), (.0207, .0012), (.0200, .0020), (.0156, .0020)], 26, (*SA, 0), (*ax, 0), angle=30); fw = SN if SN[0] > 0 else -SN; X = np.stack([[*fw, 0], [*ax, 0], [0, 0, 1]], 1); ears = [boxg((.0110, .0104, .0050), (*(SA - ax * .0053 + fw * .0225), s * .0036), X, .0009) for s in (1, -1)]
    hs = [lathe([(.0296, .5872), (.0300, .5866), (.0300, .5861), (.0292, .5855), (.0190, .5855)], 24, (*S0, 0), (*SU, 0), angle=30), lathe([(.0283, .6898), (.0287, .6906), (.0287, .6930), (.0264, .6946), (.0190, .6946)], 24, (*S0, 0), (*SU, 0), angle=30)]; return cat([pvl, col, *ears, *hs])


def g_collar_bolt(): ax = -SD; fw = SN if SN[0] > 0 else -SN; return bolt((*(SA - ax * .0053 + fw * .0232), .0061), (0, 0, 1), .0036, .0028, segs=9)


def g_frame_black():
    """Cups of the bottom bracket, seat post."""
    cups = pair(lathe([(.0238, .0410), (.0238, .0440), (.0224, .0452), (.0206, .0479)], 22, angle=30)); cl = v2(-.1731, .4780) + SHIFT; d = unit(cl - SA); return cat([cups, lathe([(.0155, -.020), (.0155, .0740), (.0150, .0780), (0, .0790)], 20, (*SA, 0), (*d, 0))])


def g_ports():
    """Rubber grommets of the inner cables."""
    sol = Frame.front()[2]['dt']; out = []
    for z, q in PORTS: h, _ = sol.ray([(*q, z * .06)], [(0, 0, -z)], .06); out.append(lathe([(.0074, -.0030), (.0074, .0008), (.0062, .0022), (.0044, .0026), (.0032, .0010)], 12, h[0], unit([.45, .40, z * 1.0]), angle=40))
    return cat(out)


PORTS = [(1, tuple(DP(DL - .034, .0120))), (1, tuple(DP(DL - .050, .0010)))]


# ---- idler on the main pivot
def g_idler():
    """The pulley: 18 teeth worn bright, the cut edges of its body, the ground bearing."""
    z1 = B.ZC + .0032; rp = B.PITCH / (2 * math.sin(math.pi / B.N_IDLER)); t = B.tips(plate(B.teeth(B.N_IDLER, .0026, .20, wide=.10), [circle(.0262, 28)], B.ZC - .0016, B.ZC + .0016, 0, angle=25), rp - .0050, rp + .0010, '#333437', '#b4b8bd'); b = lathe([(.0152, z1 - .0004), (.0152, z1 + .0008), (.0145, z1 + .0014), (.0124, z1 + .0014)], 22, angle=30).tint('#8d9196')
    return cat([t.move((*P, 0)), idler_body()[1].tint(CUT), b.move((*P, 0))])


def idler_body():
    """Turned and milled: six windows, a rim, the seat of the bearing. -> body, its chamfers."""
    win = [np.array(round_poly([(r * math.cos(q + a), r * math.sin(q + a)) for r, a in ((.0240, -.36), (.0240, .36), (.0178, .28), (.0178, -.28))], .0024, 1)) for q in np.arange(6) * math.pi / 3 + .2]; return [g.move((*P, 0)) for g in cut_apart(milled(circle(.0282, 30), B.ZC - .0030, B.ZC + .0032, .0008, holes=win, back=False, hc=.0006))]


def g_idler_disc(): return idler_body()[0]


def g_idler_hub(): z = B.ZC + .0040; return lathe([(.0126, z), (.0100, z)], 22).tint('#17181a').move((*P, 0))


def g_guide(): return skid(((.0790, -38), (.0790, -86), (.0760, 25)))


def g_chain_guides(): return slider(B.chain_circles(B.CAGE_DA), .0080)


def g_idler_guard():
    """Plate behind the pulley, held by the pivot, with a hood over the chain."""
    q = lambda r, d: P + r * np.array([math.cos(math.radians(d)), math.sin(math.radians(d))]); sector = lambda r0, r1, a0, a1, n: np.array([q(r0, d) for d in np.linspace(a0, a1, n)] + [q(r1, d) for d in np.linspace(a1, a0, n)])
    o = blob([circ2(P, .0292), (cap2(q(.0280, 50), q(.0445, 44), .0080, .0050), .008), (cap2(q(.0280, 116), q(.0445, 124), .0080, .0050), .008)], tol=.0008); return cat([plate(o, [circle(.0246, 22) + P], .0503, .0522, .0005), plate(sector(.0434, .0470, 34, 134, 9), [], .0503, .0652, .0010), plate(sector(.0398, .0470, 40, 128, 8), [], .0646, .0662, .0006)])


def sleeve(p, d): return lathe([(.0050, -.0130), (.0050, .0028), (.0043, .0038), (.0026, .0042)], 10, p, d, angle=40)              # rubber sleeve where the brake hose leaves the top of the stay


def g_swing_lines():
    """Shift cable and rear brake hose where they leave the stays."""
    M3, o = B.CAL_R; cal = lambda x, y, z: tuple(M3 @ np.array([x, y, z]) + o); H = B.DER_H; sol = Frame.arm()[2]
    sh = catm([(-.3585, .0285, .0720), (-.3670, .0260, .0840), (-.3820, .0200, .0932), (-.4150, .0060, .0990), (-.4520, -.0010, .1010), (-.4720, -.0160, .1000), (-.4700, -.0380, .0960), (H[0] - .0060, H[1] - .0140, .0930)], 2); br = catm([(-.3220, .1045, -.0695), (-.3360, .0995, -.0702), (-.3490, .0968, -.0708), (-.3600, .0973, -.0709), cal(.0365, .0215, -.0078)], 3); fer = lathe([(.0033, 0), (.0033, .010), (.0024, .0115)], 8, sh[-1], sh[-1] - sh[-2])
    def port(path, k, sd):
        q = path * [1, 1, sd]; d = np.diff(q, axis=0); L = np.linalg.norm(d, axis=1); h, _ = sol[k].ray(q[1:], -d / L[:, None], .03); i = np.flatnonzero(np.linalg.norm(np.nan_to_num(h, nan=9.0) - q[1:], axis=1) <= L + 1e-6); p = h[i[-1]] if len(i) else q[1]; j = i[-1] if len(i) else 0;      # the last piece of the path that comes out of the skin
        n = np.array([0, 0, 1.0]) + .45 * d[j] / L[j]; return lathe([(.0064, -.0040), (.0064, .0008), (.0053, .0024), (.0026, .0030)], 12, p * [1, 1, sd], n * [1, 1, sd], angle=40)
    return cat([sweep(sh, .0024, 6, angle=100), port(sh, 'cs', 1), sweep(br, .0027, 6, caps=False, angle=100), sleeve(br[5], br[5] - br[4]), B.fitting(cal(*B.CAL_IN), M3 @ np.array([1.0, 0, 0])), fer])


HOSE = np.array([-.0300, .0665, -.0190]), np.array([(-.0530, .0712, -.0285), (-.0690, .0865, -.0390), (-.0730, .1090, -.0440)])      # port in the milled block, points up to the chain stay


def g_bow(): return cat([bow(lambda q: rot2(HOSE[0][:2], P, -kin(q)['th']), *HOSE), collar((-.0723, .1037, -.0430), (.32, -.95, 0))])


def skin(tube, i, js, th, ends, patch, scale, border=.0002, lip=False):
    """Moulded guard on a tube: stations i, section points js (in order across), th thick, thinning out over `ends` metres at both ends and at its sides."""
    Pq, N = tube.P[i][:, js], tube.N[i][:, js]; s = tube.u[i] - tube.u[i[0]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Pq[len(i) // 2], axis=0), axis=1))]; k = np.clip(np.minimum(s, s[-1] - s) / ends, 0, 1) ** .6; e = np.clip(np.minimum(L, L[-1] - L) / .007, 0, 1) ** .6; h = th * k[:, None] * e[None]; h[0] = h[-1] = -border; h[:, 0] = h[:, -1] = -border
    if lip:                                              # the ends stand up from the tube with a round edge instead of running out on it
        t = np.r_[0, .0010, .0040, s[(s > .012) & (s < s[-1] - .012)], s[-1] - np.array([.0040, .0010, 0])]; at = lambda X: np.stack([np.interp(t, s, c) for c in X.reshape(len(s), -1).T], 1).reshape(len(t), *X.shape[1:]); Pq, N = at(Pq), unit(at(N)); f_ = np.r_[-.45, .62, 1, np.ones(len(t) - 6), 1, .62, -.45]; h = th * f_[:, None] * e[None]; h[:, 0] = h[:, -1] = -border; h[0] = h[-1] = -.45 * th; s = t; i = t
    Y = Pq + N * h[..., None]; uv = B.atlas_uv(patch, np.clip(s / scale[0], 0, 1)[:, None] * np.ones(len(js)), np.clip(.5 + (L - L[-1] / 2) / scale[1], 0, 1)[None] * np.ones((len(i), 1))); g = grid(Y, uv=uv, angle=42); f, _ = face_normals(g.V, g.F)
    from scipy.spatial import cKDTree
    q = N.reshape(-1, 3)[cKDTree(Y.reshape(-1, 3)).query(g.V[g.F].mean(1))[1]]
    if (f * q).sum() < 0: g.F = g.F[:, ::-1].copy(); g.UV = g.UV[:, ::-1].copy(); g.N = None; g.normals(42)
    return g


def dense(rows_tube, n):
    """The same tube with n times the stations."""
    return rows_tube


def g_dt_guard():
    dt = t_down_fine(); m = dt.P.shape[1]; half = m // 2; js = [q % m for q in range(half - 4, half + 5)]; i = np.flatnonzero((dt.u > .018) & (dt.u < .300)); return skin(dt, i, js, .0032, .012, 'dtg', (.362, .104), lip=True)


def t_down_fine(): t = t_down(); rows = [(*t.X[i], tuple(t.S[i])) for i in range(len(t.X))]; return Tube(rows, n=3)


def g_stay_guard():
    cs = stay(CS_ROWS, .0048, n=3, k=2); m = cs.P.shape[1]; h = m // 2; js = [q % m for q in range(-5, 6)]; i = np.flatnonzero((cs.X[:, 0] < -.110) & (cs.X[:, 0] > -.365)); return skin(cs, i, js, .0032, .012, 'stay', (.292, .072))


# ======================================================================================================================
# Livery
# ======================================================================================================================
_h = lambda P_, w: [(w - x, y) for x, y in P_[::-1]]
_O = [(0, .17), (.17, 0), (.43, 0), (.43, .25), (.33, .25), (.27, .31), (.27, .69), (.33, .75), (.43, .75), (.43, 1), (.17, 1), (0, .83)]; _A = [(0, 0), (.27, 0), (.27, .27), (.43, .27), (.43, .49), (.27, .49), (.27, .69), (.33, .75), (.43, .75), (.43, 1), (.20, 1), (0, .80)]
STENCIL = {  # block letters with the bridges of a stencil
    'B': (.96, [[(0, 0), (.27, 0), (.27, 1), (0, 1)], [(.34, 1), (.80, 1), (.94, .86), (.94, .60), (.85, .51), (.96, .40), (.96, .15), (.81, 0), (.34, 0), (.34, .23), (.64, .23), (.69, .28), (.69, .35), (.64, .40), (.34, .40), (.34, .61), (.62, .61), (.67, .66), (.67, .72), (.62, .77), (.34, .77)]], []),
    'O': (.94, [_O, _h(_O, .94)], []), 'R': (.98, [[(0, 0), (.27, 0), (.27, 1), (0, 1)], [(.34, 1), (.80, 1), (.95, .85), (.95, .52), (.84, .41), (.98, 0), (.70, 0), (.57, .37), (.34, .37), (.34, .59), (.62, .59), (.68, .65), (.68, .71), (.62, .77), (.34, .77)]], []),
    'A': (.94, [_A, _h(_A, .94)], []), 'N': (.98, [[(0, 0), (.27, 0), (.27, 1), (0, 1)], [(.71, 0), (.98, 0), (.98, 1), (.71, 1)], [(.33, 1), (.33, .62), (.65, 0), (.65, .38)]], []),
}
NAME = logo('BORAN', STENCIL, h=.0430, gap=.17, sx=1.22, kern={})


SIGN = [np.array(q, float) for q in ([(-.34, -.5), (.34, -.5), (.5, -.34), (.5, .34), (.34, .5), (-.34, .5), (-.5, .34), (-.5, -.34)], [(.13, .40), (-.27, -.07), (-.03, -.07), (-.13, -.40), (.27, .07), (.03, .07)])]      # sign of the brand: a flash in a plate with cut corners


def design(tag, ink):
    """Body in the first colour. On the down tube a stamped field in the second one, on it the name in the fourth with a thin rim and a shadow in the first; stripes in the third."""
    x, y, z = ink.x, ink.y, ink.z; R_ = z > 0; w = NAME[2]; across = lambda s, a, wt: np.where(R_, s - a, a + wt - s)
    if tag == 'dt':
        s, h = (x - DA[0]) * DD[0] + (y - DA[1]) * DD[1], (x - DA[0]) * DN[0] + (y - DA[1]) * DN[1]; s0, s1 = .128, .128 + w + .044; q = np.where(R_, s, s0 + s1 - s); ink.put(1, np.maximum(s0 - q, q - s1))
        for k in range(3): ink.put(1 if k else 2, np.abs(s - s1 - .0085 - k * .0100) - (.0032 if k == 0 else .0024 - k * .0004))
        ink.put(2, np.abs(s - s0 + .0085) - .0032); n = ink.poly(q - (s0 + .022), h + .0215, NAME[0]); ink.put(0, ink.poly(q - (s0 + .0252), h + .0247, NAME[0]) - .0014); ink.put(0, n - .0018); ink.put(3, n)      # rim and shadow in the first colour: where field and letters are both pale they alone carry the name
        c = DP(.5200, .0045); X, Y = (x - c[0]) * np.where(R_, 1, -1) / .040, (y - c[1]) / .040; ink.put(1, ink.poly(X, Y, SIGN[:1]) * .040, (np.abs(z) > .012) * 1.0); ink.put(2, ink.poly(X, Y, SIGN[1:]) * .040, (np.abs(z) > .012) * 1.0)      # the sign below the head tube
        for i, t in enumerate(('KARGI  HALKA', 'TIRTIK  ZAPT')): b = strokes(t, .0064)[1]; ink.text(1, across(s, .0660 - b / 2, b), h - .0030 + i * .0112, t, .0064, .20)            # who builds the parts
    elif tag == 'tt':
        s, h = (x - TA[0]) * TD[0] + (y - TA[1]) * TD[1], (x - TA[0]) * TN[0] + (y - TA[1]) * TN[1]; ink.put(1, np.maximum(.385 - s, s - .478)); ink.put(2, np.abs(s - .3765) - .0030); ink.put(2, np.abs(s - .4865) - .0030); t = 'ALÜMİNYUM 200'; b = strokes(t, .0062)[1]; ink.text(2, across(-s, -.4315 - b / 2, b), h + .0035, t, .0062, .20)
    elif tag == 'cs':
        ink.put(1, np.maximum(x + .148, -.176 - x)); ink.put(2, np.abs(x + .1435) - .0022); ink.put(2, np.abs(x + .1805) - .0022)
    elif tag == 'ss':
        d = unit(v2(-.41, .0332) - v2(-.152, .2325)); n = left(d); n = n if n[1] > 0 else -n; s, h = (x + .152) * d[0] + (y - .2325) * d[1], (x + .152) * n[0] + (y - .2325) * n[1]; ink.put(1, np.maximum(.076 - s, s - .180)); ink.put(2, np.abs(s - .0705) - .0022); ink.put(2, np.abs(s - .1855) - .0022)
        hh = .0112; L = logo('BORAN', STENCIL, h=hh, gap=.17, sx=1.3, kern={}); t = ink.poly(np.where(R_, .128 + L[2] / 2 - s, s - .128 + L[2] / 2), h + hh / 2, L[0]) + (np.abs(z) < np.interp(-x, [-q[0] for q in SS_ROWS], [q[2] for q in SS_ROWS])); ink.put(0, t - .0008); ink.put(3, t)      # only on the outside: seen through the wheel it would stand mirrored
    elif tag == 'st':                                                        # three bars at the back of the seat tube, for those who ride behind
        s, h = (x - SA[0]) * SD[0] + (y - SA[1]) * SD[1], (x - SA[0]) * SN[0] + (y - SA[1]) * SN[1]
        for i in range(3): ink.put(2, np.maximum(np.maximum(np.abs(s - .046 - i * .0120) - .0034, np.abs(z) - .0130), h + .006))


def tube_uv(t, g):
    """uvs of a lofted tube in metres: u along, v around, cut open at the bottom so that both sides stay whole."""
    n, m = t.P.shape[:2]; h = m // 2; per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([t.P[n // 2], t.P[n // 2][:1]]), axis=0), axis=1))]; i, j = g.F // m, g.F % m; sp = (j.max(1) - j.min(1)) > h; jj = np.where(sp[:, None] & (j < h), j + m, j); jj = jj - 0; v = np.interp(jj, np.arange(m + 1), per); wrap = jj.min(1) >= h; v = np.where(wrap[:, None], v - per[-1], v); return np.stack([t.u[i], v], -1)


def painted():
    """Everything that wears the livery -> {node: Geo}, mask."""
    c = Canvas(2048); g, w, sol, (dt, tt, st) = Frame.front(); c.add('Frame', g['dt'], tube_uv(dt, g['dt']), 'dt'); c.add('Frame', g['tt'], tube_uv(tt, g['tt']), 'tt'); c.add('Frame', g['st'], tube_uv(st, g['st']), 'st', .5)
    for k in ('ht', 'gus', 'shell'): c.solid('Frame', g[k], 0)
    c.solid('Frame', w, 0); a, w2, _, (cs, ss, br) = Frame.arm()
    for k, t in (('cs', cs), ('ss', ss)):
        uv = tube_uv(t, a[k])
        for q, f in ((a[k], uv), (a[k].mirror_z(), uv[:, ::-1])): c.add('Swingarm', q, f, k, .8)
    c.solid('Swingarm', cat([w2, w2.mirror_z(), br.geo()]), 0); return c.finish(design)


# ======================================================================================================================
# Assembly
# ======================================================================================================================
MASK = {}
RAW, CUT = '#a9adb3', '#e4e7ea'                       # milled aluminium, edges cut after anodising


def p_frame():
    g, MASK['m'] = painted(); MASK['arm'] = g['Swingarm']; f = Frame.front()[0]
    yield 'Frame', 'PAINT_Frame', g['Frame']
    yield 'Frame', 'Brushed', cat([f['block'], f['ears']]).tint(RAW)
    yield 'Frame', 'Metal', g_frame_metal()
    yield 'Frame', 'PAINT_Accent', g_frame_accent()
    yield 'Frame', 'Black', B.post_print(SA, unit(v2(-.1731, .4780) + SHIFT - SA), .0120)
    yield 'Frame', 'Black', cat([g_frame_black().tint(B.BLK), collar(HOSE[0], (-1, 0, 0)).tint('#18191b')])


def p_swing():
    a = Frame.arm()[0]
    if 'arm' in MASK: yield 'Swingarm', 'PAINT_Frame', MASK['arm']
    yield 'Swingarm', 'Brushed', pair(cat([a['yoke'], a['drop']])).tint(RAW)
    yield 'Swingarm', 'Ano', B.g_brake_bracket().tint(B.ANO)
    yield 'Swingarm', 'Metal', B.g_bracket_bolts()
    yield 'Swingarm', 'Black', g_bow().tint('#18191b')


def p_linkage():
    a, b = g_rocker()
    yield 'Rocker', 'PAINT_Accent', a
    yield 'Rocker', 'Metal', cat([b.tint(CUT), g_rocker_metal()])
    yield 'Link', 'AnoMatt', g_dogbone()
    yield 'Link', 'Metal', g_link_metal()


def p_guards():
    yield 'Frame', 'Rubber', cat([g_dt_guard(), g_ports().tint('#242527')])
    yield 'Swingarm', 'Rubber', g_stay_guard()


SHOCK = Shock(float(np.linalg.norm(M - U)), top=(.0266, .0130), low=(.0117, .0126), can=(.0462, -.0150, .0940), wire=.0050, rad=.0228)


def p_shock(): yield from SHOCK.parts(U, M)


PARTS = {**B.PARTS, 'frame': p_frame, 'swingarm': p_swing, 'linkage': p_linkage, 'shock': p_shock, 'guards': p_guards}


def adopt():
    clamp = B.g_saddle_clamp; B.g_saddle_clamp = lambda: clamp().move((*SHIFT, 0)); B.g_collar_bolt, B.g_swing_lines, B.g_idler, B.g_idler_disc, B.g_idler_hub, B.g_idler_guard, B.g_guide, B.g_chain_guides, B.g_guide_bolts = g_collar_bolt, g_swing_lines, g_idler, g_idler_disc, g_idler_hub, g_idler_guard, g_guide, g_chain_guides, skid_bolts; sol = Frame.front()[2]['dt']
    for h, (z, q) in (('hose0', PORTS[0]), ('hose1', PORTS[1])):
        if h in B.HOSES: a, b, r, p = B.HOSES[h]; e = sol.ray([(*q, z * .06)], [(0, 0, -z)], .06)[0][0] + [0, 0, z * .0010]; B.HOSES[h] = (a, b, r, [p[0], p[1], B.hose_bend(h, e), e])
    B.RIG['hoses'] = [{'a': a, 'b': b, 'r': r, 'p': [[round(float(v), 5) for v in q] for q in p]} for a, b, r, p in B.HOSES.values()]; B.RIG.update(bare=True, spring=[SHOCK.s0, round(SHOCK.s1, 5)]); d = unit(M - U); B.NODES['ShockSpring'] = ('ShockBody', (*(U + d * SHOCK.s0), 0), math.atan2(-d[1], -d[0]) - math.pi / 2)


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
    pairs = [('frame', 'arm'), ('frame', 'wheel'), ('frame', 'link'), ('frame', 'rocker'), ('frame', 'shock'), ('frame', 'shaft'), ('arm', 'wheel'), ('arm', 'link'), ('arm', 'rocker'), ('arm', 'shock'), ('arm', 'shaft'), ('link', 'shock'), ('link', 'wheel'), ('rocker', 'shock'), ('rocker', 'wheel'), ('crank', 'arm'), ('shock', 'wheel')]
    for t in (0, .05, .10, .15, .20):
        q = kin(t); mv = {'arm': (P, P, q['th']), 'wheel': (P, P, q['th']), 'link': (T, q['t'], q['li']), 'rocker': (R, R, q['ro']), 'shock': (U, q['u'], q['sh']), 'shaft': (M, M, q['sh'])}; now, tree = {}, {}
        for n, x in G.items(): o, p, a = mv.get(n, (P, P, 0)); now[n] = Geo(x.V.copy(), x.F).rz(a, o).move((*(p - o), 0)); tree[n] = B.bvh_of([now[n]])
        piv = np.array([P, R, M, q['t'], q['s'], q['u']]); out = []
        for a, b in pairs:
            i = np.array([x[0] for x in tree[a].overlap(tree[b])], int)
            if not len(i): continue
            c = now[a].V[now[a].F[np.unique(i)]].mean(1); c = c[np.linalg.norm(c[:, None, :2] - piv, axis=2).min(1) > .0215]
            if len(c): out.append(f'{a}/{b} {len(c)} at {np.round(c.mean(0) * 1000).astype(int).tolist()}')
        w = now['wheel']; near = lambda n: 1000 * min(tree[n].find_nearest(Vector(v))[3] for v in w.V[(np.hypot(w.V[:, 0] - q['ax'][0], w.V[:, 1] - q['ax'][1]) > .34)][::2].tolist())
        print(f'{t * 1000:4.0f} mm: tyre to frame and saddle {near("frame"):.1f}, to swingarm {near("arm"):.1f} |', '; '.join(out) or 'nothing touches')
    for t in (.10, .15, .18, .20):                                          # fork: tyre, crown and fender against the frame
        tr = B.bvh_of([G['frame']]); f = g('ForkLower', 'FrontWheel'); f.move((*(SU * t), 0)); i = np.array([x[1] for x in tr.overlap(B.bvh_of([f]))], int); near = min(tr.find_nearest(Vector(v))[3] for v in f.V[(f.V[:, 0] < .62) & (np.abs(f.V[:, 2]) < .05)].tolist())
        print(f'{t * 1000:4.0f} mm at the fork: {near * 1000:.1f} mm to the frame,', f'{len(np.unique(i))} overlap at {np.round(f.V[f.F[np.unique(i)]].mean((0, 1)) * 1000).astype(int).tolist()}' if len(i) else 'nothing touches')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default=','.join(PARTS)); ap.add_argument('--out', default='assets/models/bike_dh.glb'); ap.add_argument('--warm', type=float, default=0); ap.add_argument('--fast', action='store_true'); ap.add_argument('--kin', action='store_true'); ap.add_argument('--check', action='store_true'); ap.add_argument('--whole', action='store_true'); a = ap.parse_args()
    bkit.reset()
    if a.kin: return kin_table()
    own_atlas(); adopt()
    if a.warm: B.DEADLINE[0] = a.warm
    try:
        bucket = assemble(a.parts.split(',')); bucket = bucket if a.whole or a.check else B.split(bucket, False)
        if a.check: return check(bucket)
        if not a.fast: bucket = B.finish(bucket, 'dh')
    except B.OutOfTime as e: log('cache not complete yet, next:', e); return
    if a.warm: log('cache warm'); return
    tmp = os.path.join(B.CACHE, 'tex_dh'); os.makedirs(tmp, exist_ok=True); tex = {}; f = lambda n: os.path.join(tmp, n + '.webp'); BC_ = 'baseColorTexture'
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
