"""What paint, glass, chrome and enamel in the street mirror: a real street instead of a plain sky. Houses with windows, cornices and shop fronts on both
sides, the paved road with its kerb and the shadow of the thing itself, a strip of sky above the roofs, and the glint of the sun. Same call as
trace.reflect(); kit_street.py puts it in its place (only in that process)."""
import math
import numpy as np
from noise import fbm, rand, step
from trace import EPS, basis, fork

# look: distance of the houses opposite and behind (from the middle of the thing), lowest and highest roof, share of windows
STREET = dict(balat=(9.0, 2.6, 6.5, 11.0, 1.0), istanbul=(9.5, 2.8, 9.0, 16.0, 1.0), mardin=(8.0, 2.6, 5.0, 9.0, 0.6), liman=(26.0, 9.0, 5.0, 12.0, 0.35), uludag=(30.0, 12.0, 4.0, 9.0, 0.3))
TONES = np.array([(1.0, 1.0, 1.0), (1.12, 0.92, 0.72), (0.74, 0.88, 1.04), (1.08, 1.02, 0.84), (1.02, 0.70, 0.62), (0.78, 0.94, 0.80), (1.16, 1.10, 1.02), (0.92, 0.80, 0.66)], np.float32)
WIDE = 5.4                                                                       # one house


def _front(look, X, Z, side, light, blur, amb):
    """Colour of a house front at X, Z (metres). light: irradiance / π on the wall. → colour, height of the roof at X"""
    y0, y1, h0, h1, wn = STREET.get(look.base, STREET['balat']); i = np.floor(X / WIDE).astype(int); r = rand(i, np.full(len(X), side), seed=5); r2 = rand(i, np.full(len(X), side), seed=9); H = h0 + (h1 - h0) * r
    c = look.wall * TONES[(r2 * 7.99).astype(int)]; u = X / WIDE - i; w3 = u * 3 % 1; st = (Z - 0.35) / 3.1; fz = st % 1; up = st >= 1; sharp = np.clip(1.15 - 2.6 * blur, 0, 1); k = lambda m: (m * sharp)[:, None]
    fr = up & (np.abs(w3 - .5) < .29) & (np.abs(fz - .52) < .345); gl = up & (np.abs(w3 - .5) < .215) & (np.abs(fz - .52) < .285) & (np.abs(w3 - .5) > .018); shop = ~up & (np.abs(u - .5) < .40) & (fz < .80); door = shop & (np.abs(u - .36) < .012); awn = ~up & (fz > .80) & (fz < .98) & (np.abs(u - .5) < .43); band = np.abs(st - np.round(st)) < .035
    c = np.broadcast_to(c, (len(X), 3)) * light[:, None]; white = np.array((.80, .78, .72), np.float32) * light[:, None]; glass = (look.mid * .30 + look.hor * .12) * look.power * .55; dark = amb * .10
    aw = np.stack([np.array(((.62, .10, .07), (.10, .28, .18), (.12, .20, .42), (.72, .48, .12)), np.float32)[(r * 3.99).astype(int)]], 0)[0] * light[:, None]; aw = np.where(((u * 26) % 1 < .5)[:, None], aw, white)
    c = c + (white * .92 - c) * k(band * .6); c = c + (white - c) * k(fr * wn); c = c + (glass - c) * k(gl * wn); c = c + (dark - c) * k(shop * wn); c = c + (white * .7 - c) * k(door * wn); c = c + (aw - c) * k(awn * wn)
    top = step(Z, H - .42, H - .38); c = c * (1 - .45 * step(Z, H - .75, H - .42) * (1 - top))[:, None]; c = c + (white - c) * (top * .6)[:, None]; return c, H


def env(look, P, d, blur, shade=None):
    """What a ray from P in direction d meets once it has left the thing. blur: roughness (n,). shade: function (points) → share of sun on the ground"""
    yo, yn, h0, h1, _ = STREET.get(look.base, STREET['balat']); n = len(P); L = look.dir; big = 1e6; E = look.sun / math.pi; lamp = look.lamps[1] * 0.035 if look.lamps else 0.0
    amb = (look.mid * 0.5 + look.hor * 0.3 + look.zen * 0.2) * look.power; e_sun = E * max(0.0, L[2]) + lamp; dz = d[:, 2]; dy = d[:, 1]
    tg = np.where(dz < -1e-4, -P[:, 2] / np.minimum(dz, -1e-4), big); to = np.where(dy < -1e-4, (-yo - P[:, 1]) / np.minimum(dy, -1e-4), big); tn = np.where(dy > 1e-4, (yn - P[:, 1]) / np.maximum(dy, 1e-4), big); tg = np.maximum(tg, 0)
    out = look.sky(np.column_stack([d[:, :2], np.maximum(dz, 0.02)])).astype(np.float32); hor = look.hor * look.power
    for side, t, y, ny in ((1, to, -yo, 1.0), (2, tn, yn, -1.0)):
        k = np.nonzero((t < tg) & (t < 160))[0]
        if not len(k): continue
        X, Z = P[k, 0] + d[k, 0] * t[k], P[k, 2] + dz[k] * t[k]; s = max(0.0, L[1] * ny); low = (h0 + h1) / 2 - (yo + yn) * L[2] / max(abs(L[1]), 1e-3); lit = s * step(Z, low - .15, low + .15) if s > 0 else np.zeros(len(k)); li = (E * lit[:, None] + amb * .52 + e_sun * .13); c, H = _front(look, X, Z, side, np.ones(len(k), np.float32), blur[k], amb / np.maximum(li.mean(0), 1e-3)); c = c * li
        haze = np.clip(t[k] / 160, 0, 1)[:, None] ** 1.2; c = c + (hor * .9 - c) * haze; w = step(H - Z, -.02, .02)[:, None]; out[k] = out[k] + (c - out[k]) * w
    k = np.nonzero((tg <= to) & (tg <= tn))[0]
    if len(k):
        X, Y = P[k, 0] + d[k, 0] * tg[k], P[k, 1] + dy[k] * tg[k]; f = fbm(np.column_stack([X * .9, Y * .9, np.zeros(len(k))]).astype(np.float32), 1, 3, .6, 4); sh = np.ones(len(k), np.float32) if shade is None else shade(np.column_stack([X, Y, np.full(len(k), .012)]).astype(np.float32)); near = np.exp(-np.maximum(tg[k], 0) / .55)
        q = np.clip(1.2 - 2.5 * blur[k], 0, 1) * np.clip(1.2 - tg[k] / 12, 0, 1); jx, jy = np.abs((X / .34 + .5 * (np.floor(Y / .22) % 2)) % 1 - .5), np.abs(Y / .22 % 1 - .5); joint = np.maximum(jx, jy) > .455; kerb = np.abs(np.abs(Y + (yo - yn) / 2) - (yo + yn) / 2 + 1.25) < .10
        c = look.street * (.86 + .28 * f)[:, None] * (1 - .30 * joint * q)[:, None] * (1 + .35 * kerb)[:, None] * (e_sun * (.10 + .74 * sh)[:, None] + amb * .72 * (1 - .62 * near)[:, None]); haze = np.clip(tg[k] / 120, 0, 1)[:, None]; out[k] = c + (hor * .85 - c) * haze
    return out


def mirror(sc, look, P, N, NG, eye, rough, n=8, seed=3, off=None):
    """trace.reflect() with the street of env() and the glint of the sun. → radiance (n, 3)"""
    eyes = np.atleast_2d(np.asarray(eye, np.float32)); P, N, NG = (a.astype(np.float32) for a in (P, N, NG)); E = look.sun / math.pi; off = np.broadcast_to(np.zeros(3, np.float32) if off is None else np.asarray(off, np.float32), P.shape); L = look.dir.astype(np.float32); Ls = lambda m: np.broadcast_to(L, (m, 3))

    def f(c, i):
        r = np.random.default_rng(seed + i); w0 = off[c]; p, nn, g, rr = P[c], N[c], NG[c], rough[c]; m = len(p); out = np.zeros((m, 3), np.float32); t, b = basis(nn)
        for k in range(n):
            v = p - eyes[k % len(eyes)] - w0; v /= np.linalg.norm(v, axis=1, keepdims=True); u = (k + r.random(m)) / n; a2 = np.maximum(rr, 0.02) ** 4; ct = np.sqrt((1 - u) / (1 + (a2 - 1) * u)); st = np.sqrt(np.maximum(0, 1 - ct * ct)); ph = 2 * math.pi * r.random(m); h = t * (st * np.cos(ph))[:, None] + b * (st * np.sin(ph))[:, None] + nn * ct[:, None]; d = v - 2 * (v * h).sum(1)[:, None] * h; d -= np.minimum((d * g).sum(1) - 0.01, 0)[:, None] * g; d = (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)
            q, tt = sc.hit(p + g * EPS, d); miss = q < 0; c_ = np.zeros((m, 3), np.float32)
            if miss.any(): c_[miss] = env(look, p[miss], d[miss], rr[miss], lambda G: sc.shade(G, Ls(len(G))))
            w = np.nonzero(~miss)[0]
            if len(w): nq = sc.N[q[w]]; nq = np.where(((nq * d[w]).sum(1) > 0)[:, None], -nq, nq); cs = np.clip(nq @ L, 0, 1); vis = sc.shade(p[w] + g[w] * EPS + d[w] * (tt[w][:, None] - 1e-3) + nq * EPS, Ls(len(w))); c_[w] = sc.alb[q[w]] * (E * (cs * vis)[:, None] + look.hor * look.power * 0.45) + (0 if sc.emi is None else sc.emi[q[w]])
            out += np.minimum(c_, 8)
        out *= (np.clip((.93 - rr) / .12, 0, 1) / n)[:, None]                     # gaps between panels, thick dust: no mirror at all
        # the sun itself: a sharp glint on every edge that turns through it
        e = eyes.mean(0) + w0 - p; e /= np.linalg.norm(e, axis=1, keepdims=True); h = e + L; h /= np.linalg.norm(h, axis=1, keepdims=True); nl, nv, nh = np.clip((nn * L).sum(1), 0, 1), np.clip((nn * e).sum(1), 0, 1), np.clip((nn * h).sum(1), 0, 1); k = np.nonzero((nl > .02) & (nv > .02) & ((g * L).sum(1) > 0))[0]
        if len(k):
            a2 = np.maximum(rr[k], .13) ** 4; D = a2 / (math.pi * (nh[k] ** 2 * (a2 - 1) + 1) ** 2); G = 1 / (4 * np.maximum(nl[k], .05) * np.maximum(nv[k], .05)); s = np.minimum(D * G * nl[k], 14.0); z = s > .01; k = k[z]; s = s[z]
            if len(k): out[k] += look.sun * (s * sc.shade(p[k] + g[k] * EPS, Ls(len(k))))[:, None]
        return (out,)
    return fork(f, len(P), 40000)[0]
