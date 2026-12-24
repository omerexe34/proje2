"""Tread plate of steel ramps (material for kit_liman.py; replate.py paints it into the finished kit)."""
import numpy as np
from noise import step
from surf import C, Mat, mix, sc


def tread_plate(name, color='#70767a', seed=0, tint=0.0, pitch=.075, polish=1.0, line=0.0, rect=None, marks=(), sheet=1.22, decals=None, prints=None, rust=('#3a1c0f', '#693419', '#99582b')):
    """Tread plate: raised lenses with their light and their shadow, polished where the tyres run (around y = line). rect = (x0, x1, y0, y1): what a ramp of welded steel has at its borders: a flat bar with bolts at the foot, whose
    front edge one sees above a dark joint, bright cut edges at the sides, sheets of `sheet` metres screwed on beside every joint. Rust sits only there, a finger wide, and runs down a little from the bolts. marks: painted arrows,
    through which the lenses show."""
    base = C(color); sun = np.array((.41, -.53)) / .67                       # (where the light of the harbour comes from, seen from above)

    def lens(x, y):
        i, j = np.floor(x / pitch), np.floor(y / pitch); u, v = (x / pitch - i - .5) * pitch, (y / pitch - j - .5) * pitch; sg = np.where((i + j) % 2 == 0, 1.0, -1.0); a = (u * sg + v) * .7071; b_ = (v - u * sg) * .7071; return step((a / (pitch * .48)) ** 2 + (b_ / (pitch * .165)) ** 2, 1.0, .72)

    def f(q):
        s = seed * 13 + 1; x, y = q.x, q.y; flat = (np.abs(q.NG[:, 2]) > .3).astype(np.float32); fi = q.fbm(60, 2, .5, s); mid = q.fbm(3.3, 4, .6, s + 1); big = q.fbm(.7, 3, .6, s + 2); nb = q.fbm(13, 3, .6, s + 5); wn = np.exp(-((y - line) / .5) ** 2) * polish * step(q.fbm((.7, 5, 5), 3, .6, s + 8), .25, .6); film = step(q.fbm(1.3, 4, .6, s + 4), .44, .60)
        c = sc(mix(base * .66, base * .90, step(big, .3, .7)), .84 + .32 * mid); c = sc(c, 1 - .20 * film); c = mix(c, C('#a9adb0'), .22 * wn); rk = ha = np.zeros(q.n, np.float32); bare = flat.copy(); bolt = ring = seam = np.zeros(q.n, np.float32); cut = np.ones(q.n, np.float32); lip = np.zeros(q.n, np.float32)
        if rect:
            x0, x1, y0, y1 = rect; dy = np.minimum(y - y0, y1 - y); a = x - x0; foot = step(a, .152, .149); bare *= (1 - foot) * step(dy, .030, .034) * step(x1 - x, .026, .030)
            u = (a - .149) / sheet; k = np.round(u); u = np.where((k > 0) & (x1 - x0 - .149 - k * sheet > .3), (u - k) * sheet, 9.0); n = max(3, round((y1 - y0 - .2) / .5)); g = (y1 - y0 - .2) / n; bx = np.where(a < .22, a - .108, np.abs(u) - .055); by = ((y - y0 - .1) / g - np.round((y - y0 - .1) / g)) * g; r = np.hypot(bx, by); bolt = step(r, .0185, .0165) * flat; ring = step(r, .0245, .0215) * (1 - bolt) * flat; bare *= 1 - step(r, .030, .026)
            seam = np.maximum(step(np.abs(u), .0042, .0024), np.maximum(step(np.abs(a - .149), .0055, .0035), step(np.abs(dy - .031), .0035, .0020))) * flat
            cut = 1 - .88 * step(a, .055, .047) * flat; lip = np.maximum(step(np.abs(a - .065), .0115, .0090), np.maximum(step(np.abs(dy - .011), .0100, .0075) * (a > .055), step(np.abs(x1 - x - .011), .0100, .0075))) * flat          # dark joint at the ground, front of the plate
            d = np.minimum(np.where(a > .076, np.minimum(dy, np.minimum(np.abs(a - .149), x1 - x)), .2), np.abs(u) + .012); t = (nb - .5) * .10 - .004; rk = step(t - d, .0, .007); ha = step(t + .022 - d, .0, .022); t = .029 + (nb - .5) * .030 - r; rk = np.maximum(rk, step(t, .0, .006)); run = np.where(a < .22, 0, step(np.abs(by + (mid - .5) * .02), .012, .003) * (u < 0) * np.clip(1 - (-bx) / (.10 + .30 * big), 0, 1) * (-bx > 0)); ha = np.maximum(ha, np.maximum(step(t + .014, 0, .014), .75 * run))
        pit = step(q.fbm(26, 3, .62, s + 7) - .10 * wn, .735, .755); rk = np.maximum(rk, .8 * pit) * flat; ha = np.maximum(ha, .5 * step(q.fbm(26, 3, .62, s + 7) - .10 * wn, .69, .74)) * flat
        ma = 0.0
        if marks: mc, ma = decals(q, marks); ma = ma * (1 - .80 * step(.5 * mid + .5 * q.fbm(14, 3, .6, s + 9), .61, .69)); c = mix(c, sc(mc, .84 + .24 * mid), ma * .95)
        L = lens(x, y) * bare; sh = lens(x + sun[0] * .014, y + sun[1] * .014) * bare * (1 - L); hi = L * (1 - lens(x + sun[0] * .0075, y + sun[1] * .0075))
        c = mix(c, C('#b4babf') * (.92 + .3 * fi[:, None]), L * (.30 + .45 * wn + .20 * film) * (1 - .92 * ma)); c = mix(c, C('#eef3f6'), hi * (.50 + .35 * np.maximum(wn, film)) * (1 - .72 * ma)); c = sc(c, 1 - .58 * sh * (1 - .40 * ma)); c = mix(c, C('#8d9499') * (.9 + .2 * mid[:, None]), .75 * bolt); c = sc(c, (1 - .70 * ring) * (1 - .80 * seam)); c = sc(c, 1 - .6 * bolt * step(np.abs(bx if rect else x), .0035, .0020)); c = mix(c, C('#c6ccd0'), .85 * lip)
        c = mix(c, c * C('#c8926a') * 1.25, .60 * ha * (1 - lip)); n_ = q.fbm(24, 4, .62, 77); rc = mix(mix(C(rust[0]), C(rust[1]), step(n_, .34, .56)), C(rust[2]), step(n_, .60, .80)); c = mix(c, rc, .86 * rk * (1 - .8 * lip)); c = sc(c, cut); ty = prints(q, s) if prints else np.zeros(q.n, np.float32); c = sc(c, 1 - .42 * ty * flat)
        h = L * .0028 + fi * .0002 + bolt * .003 - seam * .002; return dict(c=c, h=h, paint=tint * (1 - rk), rough=mix(np.full(q.n, .44, np.float32), .95, np.clip(rk + .35 * (1 - np.maximum(wn, film)), 0, 1)))
    return Mat(name, f, avg=base * .8, rough=.5, spec=.6)
