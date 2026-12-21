"""Rider generator A, part 11: flat-pedal downhill shoe (left foot), as distance fields in shoe space.

Shoe space: x = 0 at the back of the heel, forward positive, y outwards (left shoe: +y = little-toe side), z = 0 on the ground.
"""
import math
import numpy as np
from rider_a_sdf import *
from rider_a_spec import V, nrm

LEN = 0.300                                                      # outsole length of the reference shoe (EU 43.5)


class Shoe:
    SOLE = P = chaikin(np.array([(.000, .000), (.006, .024), (.030, .037), (.075, .037), (.115, .040), (.155, .048), (.200, .0545), (.238, .0520), (.270, .0400), (.292, .0200), (.300, -.004), (.294, -.026), (.274, -.0420), (.240, -.0505),
                                 (.200, -.0505), (.165, -.0440), (.125, -.0350), (.085, -.0325), (.040, -.0345), (.008, -.0240)]), 2)
    ANKLE = V(.074, 0, .101)

    def __init__(self):
        st = np.array([(.006, 0, .046, .040, .022, .016, .016, 2.2), (.018, 0, .046, .055, .022, .028, .026, 2.2), (.040, 0, .046, .060, .022, .0335, .0315, 2.3), (.070, .001, .046, .062, .022, .0345, .0320, 2.3), (.100, .002, .044, .068, .022, .0350, .0325, 2.25),
                       (.130, .003, .042, .066, .022, .0380, .0340, 2.2), (.160, .003, .040, .055, .020, .0430, .0390, 2.2), (.190, .002, .038, .0445, .018, .0470, .0445, 2.25), (.220, .001, .037, .0370, .018, .0480, .0465, 2.35), (.250, -.001, .037, .0310, .017, .0430, .0415, 2.45),
                       (.275, -.003, .038, .0245, .016, .0310, .0300, 2.5), (.290, -.004, .039, .0165, .013, .0160, .0160, 2.4)])
        self.vamp = Sweep(st[:, :3], V(0, 0, 1), st[:, [3, 4, 6, 5, 7]], 60)                                # up, down, side axis = T x U = -y, so (inner, outer)
        sh = np.array([(.050, .000, .058, .046, .044, .031, .030, 2.2), (.056, .000, .085, .044, .044, .0325, .0315, 2.15), (.061, .000, .105, .0425, .0425, .0330, .0320, 2.1), (.066, 0, .128, .043, .041, .0335, .0325, 2.1), (.071, 0, .160, .043, .041, .034, .033, 2.1)])
        self.shaft = Sweep(sh[:, :3], V(1, 0, 0), sh[:, [3, 4, 5, 6, 7]], 40)

    # ---- lines on the side view -----------------------------------------------------------------------------------------
    def bottom(self, x): return np.interp(x, [-.01, 0, .012, .025, .190, .225, .260, .285, .302], [.012, .0070, .0018, 0, 0, .0010, .0060, .0125, .0190]).astype(F32)
    def foxing(self, x): return np.interp(x, [0, .03, .08, .14, .20, .24, .27, .29, .302], [.0365, .0330, .0300, .0275, .0260, .0275, .0325, .0390, .0440]).astype(F32)
    def topline(self, x): return np.interp(x, [-.01, .000, .012, .030, .055, .080, .098, .108, .125, .150], [.116, .1150, .1120, .1010, .0930, .0960, .1060, .1240, .1360, .1400]).astype(F32)

    def last(self, P): return smin(self.vamp(P), self.shaft(P), .030)

    def upper(self, P):
        x, y, z = P.T; d = self.last(P); top = self.topline(x) - z; ay = np.abs(y)
        col = bump(top, .009, .0075) * step(.108, .092, x) * .0032; h = col                                                          # padded collar
        toe = x - (.232 + 5.5 * y * y); h = h + .0014 * step(-.0009, .0009, toe) * step(.085, .070, z)                                 # toe cap
        heel = (.050 - x) + .35 * (z - .05); h = h + .0013 * step(-.0009, .0009, heel) * step(.092, .086, z)                             # heel counter
        lace = self.lace_zone(P); h = h + .0016 * step(-.0009, .0009, lace - .0165) * step(.0290, .0272, lace) * step(.222, .214, x) * step(.060, .066, z)   # eyestay
        tong = np.minimum(.0165 - lace, .5); h = h - .0016 * step(-.001, .002, tong) * step(.222, .212, x) * step(.055, .062, z)
        for k in range(6): c = self.row(k); r = np.sqrt((x - c[0]) ** 2 + (z - c[1]) ** 2 * .3); h = h - .0016 * step(.0030, .0016, np.sqrt(r ** 2 + (np.abs(lace) - .0225) ** 2))   # eyelets
        pan = poly2(x, z, chaikin(np.array([(.090, .034), (.128, .062), (.160, .078), (.176, .074), (.150, .056), (.140, .034)]), 2)); h = h + .0012 * step(.0008, -.0008, pan) * step(.012, .02, ay)      # side support
        d = d - h; return smax(d, -top, .0035)

    def lace_zone(self, P):
        """Distance across the instep from the centre line of the laces."""
        return np.abs(P[:, 1] - .002)

    def row(self, k):
        t = k / 5; return (.207 - .085 * t, .0755 + .046 * t ** 1.05)

    def laces(self, P):
        x, y, z = P.T; d = np.full(len(P), 1., F32); s = self.last(P); yy = y - .002
        for k in range(6):
            c = self.row(k); q = (x - c[0]) * .85 + (z - c[1]) * .30 + .0035 * np.sin(yy / .0225 * 1.4) * (-1) ** k; d = np.minimum(d, np.maximum(np.sqrt((q / 1.7) ** 2 + (s - .0016) ** 2) - .0021, np.abs(yy) - .0225))
        for k in range(5):
            a, b = np.array(self.row(k)), np.array(self.row(k + 1)); m = (a + b) / 2; f = np.clip(yy / .0225, -1, 1) * .5; q = (x - m[0]) - (b[0] - a[0]) * f; d = np.minimum(d, np.maximum(np.sqrt((q / 1.7) ** 2 + (s - .0010) ** 2) - .0021, np.abs(yy) - .0215) + .4 * np.maximum(np.abs(z - m[1]) - .014, 0))
        c = self.row(5); bow = np.minimum(capsule(P, V(c[0] - .002, .000, c[1] + .006), V(c[0] + .012, .022, c[1] - .008), .0024, .0030), capsule(P, V(c[0] - .002, .004, c[1] + .006), V(c[0] + .012, -.018, c[1] - .008), .0024, .0030))
        return np.minimum(d, bow)

    def body(self, P): return np.minimum(self.upper(P), smax(self.laces(P), -(self.topline(P[:, 0]) + .01 - P[:, 2]), .001))

    def sole(self, P):
        x, y, z = P.T; o = poly2(x, y, self.SOLE); b, t = self.bottom(x), self.foxing(x); m = (b + t) / 2; hh = (t - b) / 2; u = (z - m) / hh
        o = o - .0022 * (1 - np.clip(u, -1, 1) ** 2) + .0010 * step(-.25, -.45, u) * step(-.75, -.55, u)                                   # bulging side wall with a recessed line
        d = extrude(o, z - m, hh, .0028); lug = self.tread(x, y); d = np.maximum(d, -np.maximum(b + .0034 - z, -(lug)))                       # tread
        guard = smax(poly2(x, y, self.SOLE) - .0010, np.maximum(z - (t + .010 * step(.262, .285, x)), -(z - b)), .003) + step(.262, .25, x); return smin(d, np.maximum(guard, .25 - x), .003)

    def tread(self, x, y):
        """Dotted sole: negative inside a lug."""
        g = .0118; j = np.round(y / (g * .866)); xx = x - g * .5 * (j % 2); dx = xx - np.round(xx / g) * g; dy = y - j * g * .866; return np.sqrt(dx * dx + dy * dy) - .0043

    def sock(self, P):
        z = P[:, 2]; s = Sweep([(.052, 0, .070), (.066, 0, .110), (.076, 0, .150), (.086, 0, .200)], V(1, 0, 0), [(.036, .036, .0275, .0275), (.0335, .0370, .0290, .0285), (.0340, .0370, .0315, .0310), (.0360, .0390, .0350, .0340)], 30)(P)
        return s - .0006 * np.sin(z * 2 * math.pi / .0042) * step(.128, .133, z)

    BOX = (V(-.012, -.066, -.004), V(.315, .070, .150))
