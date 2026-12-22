"""rider_b: UV layout, graphics, seams and fabrics of jersey and trousers.

Graphics are laid out on the flat pattern pieces and along the limbs of the undraped garment, as in real sublimation printing, so prints
are free of projection distortion, run across seams and follow every fold. Colours are the engine's paint slots: 0 main, 1 secondary
(black), 2 accent (white), 3 detail (yellow); fractions of a slot give tints."""
import math
import numpy as np
from scipy.spatial import cKDTree
import rider_b_native as nv
from rider_b_mesh import *
from rider_b_body import sstep
from rider_b_cloth import NT, Garment, top_cage, bottom_cage
from rider_b_bake import Part, text_stamp, goat_stamp


class Canvas:
    """Layered painting with exact coverage of every paint slot."""

    def __init__(self, n, base=(1, 0, 0, 0)): self.w = np.zeros((n, 4)); self.w[:] = np.array(base, float) / sum(base)

    def paint(self, c, a):
        """c: slot number or a mix of the four slots; a: coverage per texel."""
        c = np.eye(4)[c] if np.isscalar(c) else np.array(c, float) / sum(c); a = np.clip(a, 0, 1)[:, None]; self.w = self.w * (1 - a) + c * a; return self

    @property
    def mask(self): return self.w[:, 1:]


def chains(g: Garment):
    """Seam lines as lists of cage vertices. → {name: [[ids] …]}"""
    c = g.cage; k = c.k; out = {}
    if g.kind == 'top':
        nr, nl = c.nr, k['nl']; L = c.half - c.nk
        out['side'] = [[k['tl', i]] + [k['t', i, j] for j in range(nr + 1)] for i in (7, 21)]
        out['shoulder'] = [[k['s', s, 'r', h] for h in range(L + 1)] for s in 'RL']; out['armhole'] = [k['hole' + s] + [k['hole' + s][0]] for s in 'RL']
        ring = [k[r] for r in c.ring]; out['neck'] = [ring + ring[:1]]; out['collarback'] = [[ring[6]] + [k['c', 6, lv] for lv in (1, 2, 3)]]
        out['under'] = [[k['hole' + s][7]] + [k['a', s, 7, j] for j in range(1, nl + 1)] + [k['al', s, 7]] for s in 'RL']
        out['hem'] = [[k['t', i % NT, 0] for i in range(NT + 1)]]; out['cuff'] = [[k['a', s, q % 14, nl] for q in range(15)] for s in 'RL']
    else:
        nr, nl = c.nr, k['nl']
        out['centre'] = [[k['pl', 0]] + [k['p', 0, j] for j in range(nr + 1)] + [k['cr', q] for q in (0, 1, 2)] + [k['p', 14, j] for j in range(nr, -1, -1)] + [k['pl', 14]]]
        out['inseam'] = [[k['cr', 1]] + [k['l', s, 16, j] for j in range(1, nl + 1)] + [k['ll', s, 16]] for s in 'RL']
        out['hem'] = [[k['p', i % NT, 0] for i in range(NT + 1)]]; out['cuff'] = [[k['l', s, q % 18, nl] for q in range(19)] for s in 'RL']
        out['outseam'] = [[k['p', (7 * sg) % NT, j] for j in range(nr + 1)] + [k['l', s, 7, j] for j in range(1, nl + 1)] for s, sg in (('R', -1), ('L', 1))]
    return out


CUTS = dict(top=('side', 'shoulder', 'armhole', 'neck', 'collarback', 'under'), bottom=('centre', 'inseam'))


def layout(g: Garment, up):
    """Unwraps the game mesh along its real seams; islands in metres, turned so that `up` (per vertex value) grows along v. → uv, isl"""
    S = chains(g); cut = [e for n in CUTS[g.kind] for e in g.edges(*S[n])]; uv, isl = unwrap(g.pat, g.F1, cut); out = uv.copy()
    for i in np.unique(isl):
        s = isl == i; q = uv[s] / island_scale(g.pat, g.F1, uv, s); a = q[:, 2] - q[:, 0]; b = q[:, 3] - q[:, 1]
        if (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() < 0: q[..., 0] *= -1                                  # never mirrored
        x = q.reshape(-1, 2); x = x - x.mean(0); y = up[g.F1[s]].ravel(); y = y - y.mean(); d = np.linalg.lstsq(x, y, rcond=None)[0]; d /= np.linalg.norm(d); R = np.array([[d[1], -d[0]], [d[0], d[1]]]); out[s] = q @ R.T
    return out, isl


class Print:
    """Common texel data of a garment: pattern coordinates, high-poly normals, limb coordinates, seam distances."""

    def __init__(self, g, part, tx, body, cage, ao3=None):
        self.g, self.tx, self.body, self.cage = g, tx, body, cage; self.P = tx.interp(g.pat); res = tx.res; k = cage.k
        U3 = refine(g.P1, g.F1, 2, UV=part.UV)[2]; F3 = g.F3; T = np.concatenate([F3[:, [0, 1, 2]], F3[:, [0, 2, 3]]]); uvt = np.concatenate([U3[:, [0, 1, 2]], U3[:, [0, 2, 3]]]); idx, ba = nv.raster(uvt, res, res, 3.5)
        t = idx.ravel()[tx.idx]; b = ba.reshape(-1, 3)[tx.idx].astype(float); N3 = vertex_normals(g.X3, F3); N3 = N3 + FOLDS * (N3 - vertex_normals(smooth(g.X3, F3, 70, .5), F3)); n = (N3[T[t]] * b[..., None]).sum(1); self.n = n / np.linalg.norm(n, axis=1, keepdims=True)                      # folds a little deeper than simulated
        self.ao = (ao3[T[t]] * b).sum(1) if ao3 is not None else None; self.C = chains(g); self.tag = np.repeat(g.T0, 4)[tx.face]; self.part = part
        self.limb = {}
        for s in 'RL': self.limb[s] = tx.interp(refine(g.V0, g.F0, 1, attrs=[cage.limb_table(s, getattr(body, ('arm' if g.kind == 'top' else 'leg') + s))])[4][0])

    def along(self, s, on, L1, L2):
        """Limb coordinates of the selected texels: metres from the shoulder / hip joint, angle (0 front, 90° outside), mean radius."""
        t, c, q, r = self.limb[s][on].T; return np.where(t < 1, t * L1, L1 + (t - 1) * L2), np.arctan2(q, c), r

    def flat(self, a, b):
        """Coordinates on the pattern piece that contains cage vertices a → b (its upright centre line): x to the right as seen from outside,
        y = height of the pattern. → selection, x, y, function(vertex ids on this piece) → (x, y)"""
        g, p = self.g, self.part
        def at(v, isl=None):
            f, c = np.nonzero(g.F1 == v)
            if isl is not None: m = p.isl[f] == isl; f, c = f[m], c[m]
            return p.isl[f[0]], p.uv[f[0], c[0]]
        i, ua = at(a); _, ub = at(b, i); d = (ub - ua) / np.linalg.norm(ub - ua); on = self.tx.isl == i; z = g.pat[b, 2]; f = lambda u: ((u - ub) @ np.array([d[1], -d[0]]), (u - ub) @ d + z)
        x, y = f(self.tx.uv[on]); return on, x, y, lambda ids: np.array([f(at(v, i)[1]) for v in ids])

    def dist(self, name, maxd=.03, pick=None):
        """Distance to a seam and position along it (metres, pattern space)."""
        g = self.g; pts, arc = [], []; ch = self.C[name] if pick is None else [self.C[name][pick]]
        for c in ch:
            e = g.edges(c); q = g.pat[[a for a, _ in e] + [e[-1][1]]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.arange(0, s[-1], .0008); pts.append(np.stack([np.interp(t, s, q[:, i]) for i in range(3)], 1)); arc.append(t)
        d, i = cKDTree(np.vstack(pts)).query(self.P, distance_upper_bound=maxd, workers=2); a = np.append(np.concatenate(arc), 0.0); return np.where(np.isfinite(d), d, maxd), a[i]

    def contours(self, step=.40, width=.00055, seed=4, lam=(.085, .24)):
        """Coverage of topographic map lines (a smooth height field in pattern space, so that lines run on across seams)."""
        rng = np.random.default_rng(seed); K = rng.normal(size=(9, 3)); K /= np.linalg.norm(K, axis=1, keepdims=True); l = np.geomspace(*lam, 9); K *= (2 * math.pi / l)[:, None]; A = (l / l[-1]) ** .8; ph = rng.uniform(0, 6.28, 9)
        q = self.P @ K.T + ph; f = np.sin(q) @ A; G = (np.cos(q) * A) @ K; n = self.tx.interp(vertex_normals(self.g.pat, self.g.F1)); n /= np.linalg.norm(n, axis=1, keepdims=True); G = np.linalg.norm(G - n * (G * n).sum(1)[:, None], axis=1)
        e = f / step; d = np.abs(e - np.round(e)) * step / np.maximum(G, 1e-6); return self.tx.aa(d - width) * sstep(4, 11, G)


class Range:
    """A stylised mountain range, drawn mountain by mountain from the back to the front: crooked ridge, sunny and shaded face, ragged snow cap.
    peaks: (x, height, half width at the base); lower mountains stand in front."""

    def __init__(self, peaks, period=None, rough=.0035, seed=1):
        self.M = []; per = [0] if not period else [-period, 0, period]
        for j, (px, h, w) in enumerate(sorted(peaks, key=lambda p: -p[1])):
            rng = np.random.default_rng((seed, j)); u = rng.uniform; side = 1 if u() < .5 else -1; zig = np.where(np.arange(16) % 2, 1, -1) * side; fy = np.cumsum(u(.75, 1.45, 16)); fx = np.cumsum(zig * u(.22, .52, 16) * np.diff(np.r_[0, fy])) + .10 * fy * side
            teeth = np.cumsum(u(.75, 1.30, 12)); teeth -= teeth[5] + u(-.35, .35); deep, notch = u(.76, 1.06, 12), u(.42, .60, 12); x = np.arange(-1.6 * w, 1.6 * w, .0004); q = x / w; f = 1 - np.abs(q)
            for d in (-1, 1): f = f + u(.08, .15) * np.clip(1 - np.abs(q * d - u(.36, .62)) / .17, 0, 1)                    # a shoulder on each flank
            def broken(pitch, amp): k = np.arange(x[0], x[-1] + pitch, pitch); k = k + u(-.35, .35, len(k)) * pitch; return np.interp(x, k, u(-1, 1, len(k)) * amp)
            y = h * f + (broken(.024, rough) + broken(.009, rough * .35)) * np.minimum(np.abs(x) / .018, 1); c = 1 / np.sqrt(1 + np.convolve(np.gradient(y, x), np.ones(9) / 9, 'same') ** 2)
            self.M += [(px + k, h, w, x, y, c, fy, fx, teeth, deep, notch) for k in per]

    def paint(self, cv, A, X, Y, base, dark=None, light=None, snow=None, over=0.0, step=.026, fade=(.020, .095)):
        """base, dark, light: colour mixes of a mountain and of its shaded / sunny face near the ridge; snow: (sunny, shaded) on mountains higher than `over`. A: signed distance → coverage."""
        for px, h, w, x, y, c, fy, fx, teeth, deep, notch in self.M:
            s = np.nonzero((np.abs(X - px) < 1.55 * w) & (Y < h + .004))[0]
            if not len(s): continue
            dx, v = X[s] - px, Y[s]; i = np.clip(np.round((dx - x[0]) / .0004).astype(int), 0, len(x) - 1); g = (v - y[i]) * c[i]; near = 1 - sstep(*fade, y[i] - v); ridge = (np.interp(h - v, np.r_[0, fy] * step, np.r_[0, fx] * step) - dx) * .9
            def put(col, d, k=1.0): a = np.zeros(len(X)); a[s] = A(d, s) * k; cv.paint(col, a)
            put(base, g)
            if dark: put(dark, np.maximum(g, ridge), near)
            if light: put(light, np.maximum(g, -ridge), near)
            if snow and h > over:
                D = .36 * h; per = D * .40; tx = np.repeat(teeth, 2) * per; tx[1::2] = (teeth + .5 * np.r_[np.diff(teeth), 1]) * per; ty = np.repeat(deep, 2) * D; ty[0::2] = notch * D; sn = np.maximum(g, (h - np.interp(dx, tx, ty) - .32 * h * np.abs(dx) / w - v) * .5); put(snow[0], sn); put(snow[1], np.maximum(sn, ridge))


def seam(d, a, w=.0011, depth=.0007, stitch=.0036, off=0.0):
    """Height of a sewn seam: groove, slightly raised allowances and one stitch line on each side."""
    st = (.55 + .45 * np.cos(a / stitch * 2 * math.pi)); return -depth * np.exp(-(d / w) ** 2) + .35 * depth * np.exp(-((d - .0030) / .0022) ** 2) + .00030 * np.exp(-((d - .0042 - off) / .00055) ** 2) * st


def stitches(d, a, period=.0036): return -.00022 * np.exp(-(d / .0011) ** 2) + .00042 * np.exp(-(d / .0006) ** 2) * (.5 + .5 * np.cos(a / period * 2 * math.pi))


def knit(u, v, p=.0033, depth=.00016):
    """Fine hexagonal mesh knit."""
    gx, gy = u / p, v / (p * .866); r = np.floor(gy); a = (gx + .5 * (r % 2)) % 1 - .5; b = gy - r - .5; return -depth * np.exp(-(a * a + b * b) / .045)


def twill(u, v, p=.0026, depth=.00008): return depth * np.cos((u + v) / p * 2 * math.pi) * (.7 + .3 * np.cos((u - v) / (p * 1.7) * 2 * math.pi))


def spread(on, n):
    """Values of selected texels → full array (fill elsewhere)."""
    def f(a, fill=9.0): o = np.full(n, fill, float); o[on] = a; return o
    return f


FOLDS = .7
BLACK, COAL, GREY = (0, 1, .012, 0), (0, 1, .024, 0), (0, 1, .055, 0)              # tints of the secondary colour

# around the waist: 0 front centre, ±.255 sides (rider's left +), ±.51 back centre; heights above the hip joints
JERSEY_FRONT = [(-.262, .262, .215), (-.140, .176, .150), (-.040, .206, .165), (.080, .152, .135), (.248, .252, .215), (.372, .178, .145), (.500, .190, .165), (-.392, .172, .135)]
JERSEY_BACK = [(-.350, .246, .190), (-.180, .268, .175), (-.085, .226, .150), (.030, .214, .150), (.150, .244, .165), (.330, .258, .185), (.440, .212, .140)]


def paint_range_top(cv, aa, S, hh, back, fore, on):
    """Dark red mountains in the haze, black ones with snow in front of them."""
    A = lambda d, s: aa(d, s) * on[s]; back.paint(cv, A, S, hh, (.42, .58, 0, 0), dark=(.30, .70, 0, 0)); fore.paint(cv, A, S, hh, BLACK, light=GREY, snow=((0, 0, 1, 0), (0, .30, .70, 0)), over=.172)


def paint_range_shin(cv, aa, x, up, back, fore, on):
    """The same range in red above the ankles."""
    A = lambda d, s: aa(d, s) * on[s]; back.paint(cv, A, x, up, (.40, .60, .004, 0), dark=(.28, .72, .004, 0)); fore.paint(cv, A, x, up, (1, 0, 0, 0), dark=(.62, .38, 0, 0), snow=((0, 0, 1, 0), (0, .30, .70, 0)), over=.13)


def shade_top(g, part, body, cage, ao3, word='KEÇİ', sub='DİK İNİŞ', name='KAAN', number='07'):
    W, S2, NM, NO, GO = text_stamp(word), text_stamp(sub, track=.16), text_stamp(name, track=.16), text_stamp(number, track=.10, shear=.10), goat_stamp(); fore = Range(JERSEY_FRONT, 1.02, seed=5); back = Range(JERSEY_BACK, 1.02, seed=9)

    def shade(tx):
        q = Print(g, part, tx, body, cage, ao3); P = q.P; aa = tx.aa; H = body.sk.J['hips'][2]; n = len(P); hh = P[:, 2] - H; cv = Canvas(n); tag = q.tag; u, v = tx.uv.T; k = cage.k; nr = cage.nr; h = np.zeros(n); printed = np.zeros(n); torso = np.isin(tag, ('torso', 'yoke', 'lip')); fr, bk = np.zeros(n, bool), np.zeros(n, bool)
        topo = q.contours(); cv.paint(1, topo * .17); X, Y, S = np.full(n, 9.0), np.full(n, 9.0), np.zeros(n)
        for col, sel in ((0, fr), (NT // 2, bk)):
            on, x, y, at = q.flat(k['t', col, 1], k['t', col, nr]); on_ = on & torso; sel |= on_; X[on], Y[on] = x, y - H; side = [at([k['t', i, j] for j in range(nr + 1)]) for i in (7, 21)]; hw = np.mean([np.abs(s[:, 0]) for s in side], 0); zz = np.mean([s[:, 1] for s in side], 0) - H; w = np.interp(y - H, zz, hw); f = np.clip(x / w, -1.05, 1.05) * .255; S[on] = f if col == 0 else np.where(f < 0, .51 + f, f - .51)
        # --- body: a mountain range rises from the hem
        paint_range_top(cv, aa, S, hh, back, fore, (hh < .30) & torso)
        # --- black shoulders with white piping
        d_sh, _ = q.dist('shoulder', .14); yoke = np.where(torso, d_sh - np.where(bk, .034, .050) - .16 * np.clip(.115 - np.abs(P[:, 1]), 0, .06), 9.0); cv.paint(2, aa(yoke - .0060)); cv.paint(BLACK, aa(yoke))
        # --- prints
        def put(sel, stamp, cap, y0, c=2, x0=0.0, edge=None):
            d = np.where(sel, stamp((X - x0) / cap, (Y - y0) / cap) * cap, 9.0)
            if edge: cv.paint(edge[0], aa(d - edge[1]))
            cv.paint(c, aa(d)); printed[:] = np.maximum(printed, aa(d - (edge[1] if edge else 0)))
        put(fr, W, .088, .300); put(fr, S2, .026, .254); put(bk, NO, .168, .222, edge=(1, .0100)); put(bk, NM, .036, .424)
        # --- sleeves: black from the elbow, chevron bands, badge
        L1, L2 = body.b.upper_arm, body.b.fore_arm
        for s, sg in (('R', -1), ('L', 1)):
            on = np.isin(tag, ('sleeve' + s, 'lipsleeve' + s))
            if not on.any(): continue
            al, ang, R_ = q.along(s, on, L1, L2); ang = (ang - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi; full = spread(on, n); edge = L1 * .86 - .020 * np.cos(ang); e = al - edge
            cv.paint(BLACK, aa(full(-e))); cv.paint(2, aa(full(np.abs(e + .0125) - .0062))); cv.paint(3, aa(full(np.abs(e + .0262) - .0025)))
            gs = .072; cg = GO(sg * ang * .056 / gs, (L1 * .43 - al) / gs + .5) * gs; cv.paint(2, aa(full(np.where(np.abs(ang) < 1.4, cg, 9.0))))
            cw = .030; run = (al - (L1 + .125)) * (1 if s == 'R' else -1); tw = np.where(np.abs(ang) < 1.2, S2(run / cw, -ang * .046 / cw + .5) * cw, 9.0); cv.paint(2, aa(full(tw))); printed = np.maximum(printed, np.maximum(aa(full(tw)), aa(full(np.where(np.abs(ang) < 1.4, cg, 9.0)))))
            cv.paint(3, aa(full(np.abs(L1 + L2 * .87 - al - .006) - .0030)))
        col = np.isin(tag, ('collar', 'lipcollar')); cv.paint(BLACK, col * 1.0)
        # --- sewing
        for nme in ('side', 'shoulder', 'under'): d, a = q.dist(nme); h += seam(d, a)
        d, a = q.dist('armhole'); h += seam(d, a, w=.0013, depth=.0009); d, a = q.dist('neck'); h += seam(d, a, depth=.0009); h += col * .00030 * np.cos(a / .0026 * 2 * math.pi)
        d, a = q.dist('hem', .05); hm = torso | (tag == 'lip'); h += np.where(hm, stitches(np.abs(d - .0200), a) + stitches(np.abs(d - .0236), a + .0018) + .0004 * (1 - sstep(.0195, .0212, d)), 0)
        d, a = q.dist('cuff', .05); cu = np.char.startswith(tag.astype(str), 'sleeve'); h += np.where(cu, stitches(np.abs(d - .0165), a) + .0004 * (1 - sstep(.0160, .0176, d)), 0)
        m = 1 - .75 * printed; dark = np.clip(cv.w[:, 1] - .3, 0, .7) / .7; h += knit(u, v) * m * (1 - dark) + knit(u, v, .0044, .00030) * dark * m; rough = .88 - .26 * printed - .04 * dark
        return dict(n=q.n, h=h, mask=cv.mask, rough=rough, ao=q.ao)
    return shade


# around the shin: position = angle × 55 mm (0 front, .086 outside, ±.173 back); heights above the ankle joint
SHIN_FRONT = [(-.112, .160, .125), (-.020, .124, .100), (.088, .196, .145), (.165, .120, .095)]
SHIN_BACK = [(-.165, .192, .120), (-.066, .186, .115), (.030, .176, .115), (.140, .222, .125)]


def shade_bottom(g, part, body, cage, ao3, word='DİK İNİŞ', word2='KEÇİ'):
    W, W2, GO = text_stamp(word, track=.15), text_stamp(word2), goat_stamp(); PER = 2 * math.pi * .055; fore, back = Range(SHIN_FRONT, PER, seed=3), Range(SHIN_BACK, PER, seed=8)

    def shade(tx):
        q = Print(g, part, tx, body, cage, ao3); P = q.P; aa = tx.aa; H = body.sk.J['hips'][2]; x, y, z = P.T; n = len(P); cv = Canvas(n, COAL); tag = q.tag; u, v = tx.uv.T; h = np.zeros(n); printed = np.zeros(n); rib = np.zeros(n); L1 = L2 = body.b.leg; rad = math.radians
        cv.paint(GREY, .55 * q.contours(step=.5)); deg90 = math.pi / 2
        for s, sg in (('R', -1), ('L', 1)):
            leg = np.isin(tag, ('leg' + s, 'lipleg' + s)); on = leg | ((y * sg > 0) & np.isin(tag, ('pelvis', 'lip'))); full = spread(on, n); al, ang, R_ = q.along(s, on, L1, L2); R_ = np.clip(R_, .045, .105); isleg = leg[on]; E = z[on] - H; a2 = (ang + deg90) % (2 * math.pi) - deg90            # −90° … 270°: continuous across the back
            up = L1 + L2 - al; shin = al > L1 * .8; m = lambda d, ok=True: aa(full(np.where(ok, d, 9.0)))
            # stripe down the back of the leg, growing out of a panel on the hip
            Xo = (a2 - deg90) * R_; stripe = np.abs((a2 - rad(143)) * R_) - .0120; panel = np.maximum.reduce([-(Xo + .058), Xo - (rad(53) * R_ + .0120), -(E + .190 - 1.05 * np.clip(rad(53) * R_ - Xo, -.02, .2)) * .69]); panel = np.where(E < -.30, 9.0, panel)
            d = np.minimum(np.where(E < -.05, stripe, 9.0), panel); d = np.where((a2 > -.6) & (up > .02), d, 9.0); cv.paint(2, m(d - .0045)); cv.paint(0, m(d)); cv.paint(1, full(np.where(d < -.0005, .17, 0), 0) * q.contours())
            gs = .050; gd = GO(sg * (Xo - .040) / gs, (E + .092) / gs + .5) * gs; gd = np.where((np.abs(Xo - .040) < .05) & (np.abs(E + .092) < .05), gd, 9.0); cv.paint(2, m(gd)); printed = np.maximum(printed, m(gd))
            # wordmark along the outside of the thigh, tops towards the front
            cw = .051; mid = L1 * .625; run = (al - mid) if s == 'R' else -(al - mid); w = np.where((np.abs(Xo + .012) < .075) & isleg, W(run / cw, (-Xo - .012) / cw * (1 if s == 'R' else -1) * (1 if s == 'R' else -1) + .5) * cw, 9.0); cv.paint(2, m(w)); printed = np.maximum(printed, m(w))
            # mountains around the shin
            xs, uq = np.full(n, 9.0), np.full(n, 9.0); xs[on] = (((ang + math.pi) % (2 * math.pi)) - math.pi) * .055; uq[on] = up; ok = np.zeros(n, bool); ok[on] = shin & isleg; paint_range_shin(cv, aa, xs, uq, back, fore, ok)
            # knee: moulded pad panel, stretch ribs above it and behind the knee
            f = ((ang + math.pi) % (2 * math.pi)) - math.pi; pn = np.maximum(np.abs(f) * .066 - .0600, np.abs(al - L1 - .012) - .098); cap = np.maximum(np.abs(f) * .066 - .0450, np.abs(al - L1 - .010) - .074); cv.paint(GREY, m(pn)); cv.paint((0, 1, .10, 0), m(cap) * full(.5 + .5 * np.sign(np.abs((al - L1) / .0245 % 1 - .5) - .10), 0))
            h += full(.0011 * (1 - sstep(-.0008, .0008, pn)) + stitches(np.abs(pn + .0045), al + f * .066) + .0016 * (1 - sstep(-.0012, .0012, cap)) - .0014 * np.exp(-((((al - L1) / .0245) % 1 - .5) / .055) ** 2) * (1 - sstep(-.004, -.001, cap)), 0)
            for r, pitch, dep in ((np.maximum(np.abs(f) * .072 - .066, np.abs(al - L1 + .122) - .030), .0105, .0017), (np.maximum((math.pi - np.abs(f)) * .062 - .030, np.abs(al - L1 + .005) - .070), .0090, .0013)):
                gq = 1 - sstep(-.0010, .0010, r); h += full(gq * dep * np.abs(np.sin(al / pitch * math.pi)) - .0004 * np.exp(-(r / .0009) ** 2), 0); rib += full(gq, 0); cv.paint(GREY, m(r))
            # pocket zip on the front of the thigh
            zx = (f - rad(38) + .55 * (al - L1 * .40)) * .085; zl = np.maximum(np.abs(zx) - .0032, np.abs(al - L1 * .40) - .066); h += full(-.0006 * np.exp(-((np.maximum(np.abs(zx) - .0062, np.abs(al - L1 * .40) - .069)) / .0008) ** 2) + (1 - sstep(-.0005, .0005, zl)) * (.0009 + .0006 * np.cos(al / .0028 * 2 * math.pi)), 0)
        d, a = q.dist('centre'); h += seam(d, a, depth=.0009); d, a = q.dist('inseam'); h += seam(d, a, depth=.0008); d, a = q.dist('outseam'); h += seam(d, a) * (z < H - .02)
        d, a = q.dist('cuff', .06); leg_ = np.char.startswith(tag.astype(str), 'leg') | np.char.startswith(tag.astype(str), 'lipleg'); band = leg_ * (1 - sstep(.0300, .0312, d)); h += band * .0011 * np.cos(a / .0062 * 2 * math.pi) * .5 + leg_ * stitches(np.abs(d - .0335), a); cv.paint(COAL, band)
        d, a = q.dist('hem', .06); pv = np.isin(tag, ('pelvis', 'lip')); wb = pv * (1 - sstep(.0390, .0405, d)); h += wb * .0010 + pv * stitches(np.abs(d - .0430), a); cv.paint(COAL, wb)
        rib = np.clip(rib, 0, 1); h += twill(u, v) * (1 - rib) * (1 - .8 * printed); rough = .85 - .24 * printed + .04 * rib - .05 * cv.w[:, 0]
        return dict(n=q.n, h=h, mask=cv.mask, rough=rough, ao=q.ao)
    return shade


def garment_part(g: Garment, body, style, ao3=None, looks=None):
    top = g.kind == 'top'; cage = (top_cage if top else bottom_cage)(body, style); assert np.allclose(cage.arrays()[0], g.V0); uv, isl = layout(g, g.pat[:, 2].copy())
    p = Part('jersey' if top else 'trousers', 'PAINT_Jersey' if top else 'PAINT_Pants', g.rest, g.F1, uv, isl, W=g.W, N=g.N, BV=g.P1, BN=g.N1); p.shade = (shade_top if top else shade_bottom)(g, p, body, cage, ao3, **(looks or {})); return p
