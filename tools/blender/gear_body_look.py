"""Pictures of the dressed rider without the game: draws what gear_body_pose.mjs has written down, with the light formulas of the game (standard material, coat, cloth light of
src/render/hero.js), and paints cloth that comes through a guard in magenta.

  $PY tools/blender/gear_body_look.py <folder>/<rider>_<pose> out.png "spine2:180:12:0.62 shinR:-60:10:0.36" [size=600] [ss=2] [env=shop|day] [cols=4] [leak=1] [only=ChestGear,Jersey] [clay=1] [nobike=1]
View as in tools/try/close.mjs: bone[+x,y,z]:angle round him (180 = from behind):angle above:height of the picture in metres
"""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw
import embreex.mesh_construction as mc, embreex.rtcore_scene as rs

CLOTH = ('PAINT_Jersey', 'PAINT_Pants', 'PAINT_Gloves', 'PAINT_Shoes', 'M_Body', 'M_Black'); COAT = dict(PAINT_Helmet=1, PAINT_Frame=1, PAINT_Fork=.9, PAINT_Rim=.8, PAINT_Chest=.55, PAINT_Goggles=.35, M_Lens=.9)
GEAR = ('ChestGear', 'BodyGear', 'BodyTrim'); SOFT = ('Jersey', 'Pants', 'Body', 'Pads', 'Arms')
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
sst = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


# ------------------------------------------------------------------------------------------------------------------- light
def sphere(h=48):
    t = (np.arange(h) + .5) / h * math.pi; p = (np.arange(2 * h) + .5) / h * math.pi; T, P = np.meshgrid(t, p, indexing='ij'); return np.stack([np.sin(T) * np.cos(P), np.cos(T), np.sin(T) * np.sin(P)], -1), np.sin(T) * (math.pi / h) ** 2


def radiance(kind, d):
    """Light that comes from direction d (linear)."""
    y = d[..., 1:2]
    if kind == 'day':                                                      # bright sky, white haze above the houses, warm street
        sky = np.array([.62, .80, 1.05]) * (1 - .45 * np.clip(y, 0, 1)) + np.array([.55, .50, .42]) * np.exp(-np.clip(y, 0, 1) * 7); g = np.array([.34, .30, .26]); L = np.where(y > 0, sky, g * (1 + .3 * y)); s = unit(np.array([-.45, .72, .52])); c = (d @ s)[..., None]; return L * .62 + np.array([1.0, .9, .75]) * (1.6 * np.clip(c, 0, 1) ** 40 + .3 * np.clip(c, 0, 1) ** 6)
    L = np.array([.165, .16, .155]) * (.75 + .55 * np.clip(y, -1, 1)) + np.array([.05, .045, .04])
    for c, w, e in (((-.3, .92, .25), .16, 5.0), ((.55, .80, -.20), .13, 4.0), ((-.75, .50, .45), .12, 2.4), ((.2, .25, .95), .22, 1.2), ((-.9, .15, -.3), .20, .8)): c = unit(np.array(c)); L = L + e * sst(1 - w, 1 - w * .55, (d @ c)[..., None]) * np.array([1.0, .97, .92])
    return L


class Env:
    def __init__(self, kind):
        D, w = sphere(); f = D.reshape(-1, 3); w = w.reshape(-1); L = np.maximum(radiance(kind, f), 0) * (.62 if kind == 'shop' else 1); self.h = 48; self.lv = np.array([.02, .08, .15, .25, .38, .55, .75, 1.0]); M = []
        c = np.clip(f @ f.T, -1, 1)
        for r in self.lv: a2 = max(r * r, .004) ** 2; nh2 = (1 + c) / 2; D_ = a2 / (nh2 * (a2 - 1) + 1) ** 2 * np.clip(c, 0, 1); K = D_ * w[None]; M.append((K @ L) / K.sum(1, keepdims=True))
        K = np.clip(c, 0, 1) * w[None]; self.dif = ((K @ L) / math.pi).reshape(self.h, -1, 3); self.sp = np.stack(M).reshape(len(self.lv), self.h, -1, 3)

    def _uv(self, d): t = np.arccos(np.clip(d[:, 1], -1, 1)) / math.pi * self.h - .5; p = (np.arctan2(d[:, 2], d[:, 0]) % (2 * math.pi)) / math.pi * self.h - .5; return t, p

    def _get(self, A, d, k=None):
        t, p = self._uv(d); t0 = np.floor(t).astype(int); p0 = np.floor(p).astype(int); ft, fp = (t - t0)[:, None], (p - p0)[:, None]; T = lambda i: np.clip(i, 0, self.h - 1); Q = lambda i: i % (2 * self.h); g = (lambda i, j: A[T(i), Q(j)]) if k is None else (lambda i, j: A[k, T(i), Q(j)])
        return (g(t0, p0) * (1 - fp) + g(t0, p0 + 1) * fp) * (1 - ft) + (g(t0 + 1, p0) * (1 - fp) + g(t0 + 1, p0 + 1) * fp) * ft

    def diffuse(self, d): return self._get(self.dif, d)

    def spec(self, d, r):
        x = np.interp(r, self.lv, np.arange(len(self.lv))); k = np.clip(np.floor(x).astype(int), 0, len(self.lv) - 2); f = (x - k)[:, None]; return self._get(self.sp, d, k) * (1 - f) + self._get(self.sp, d, k + 1) * f


def tone(c): m = c.max(-1, keepdims=True); k = .55 * m * m / (m * m + 9); c = c + (m - c) * k; c = c * (c * 2.43 + .16) / (c * (c * 2.36 + .66) + .13); return np.clip(c, 0, 1) ** .4545


# ------------------------------------------------------------------------------------------------------------------- scene
class Scene:
    def __init__(self, base, only=None, nobike=False):
        J = json.load(open(base + '.json')); b = open(base + '.bin', 'rb').read(); self.bones = {k: np.array(v) for k, v in J['bones'].items()}; self.dir = os.path.dirname(base); self.L = []; P, F, M, o = [], [], [], 0
        g = lambda e, k, t, c: np.frombuffer(b, t, e['n' if k != 'I' else 't'] * c, e[k]).reshape(-1, c) if c > 1 else np.frombuffer(b, t, e['n'], e[k])
        for e in J['list']:
            if e['name'] == 'Cast' or 'Shadow' in e['name'] or (only and e['name'] not in only) or (nobike and e['bike']) or e['opacity'] < .3: continue
            m = dict(e, p=g(e, 'P', '<f4', 3), nn=g(e, 'N', '<f4', 3), f=g(e, 'I', '<u4', 3).astype(int), u=g(e, 'U', '<f4', 2) if 'U' in e else np.zeros((e['n'], 2)), c=g(e, 'C', '<f4', 1) if 'C' in e else np.ones(e['n']), s=g(e, 'S', '<f4', 1) if 'S' in e else np.zeros(e['n']), r=g(e, 'R', '<f4', 3)); P.append(m['p']); F.append(m['f'] + o); M.append(np.full(len(m['f']), len(self.L))); m['o'] = o; o += e['n']; self.L.append(m)
        self.P, self.F, self.M = np.vstack(P).astype(np.float32), np.vstack(F).astype(np.int32), np.concatenate(M); self.N, self.U, self.C, self.S = (np.concatenate([m[k] for m in self.L]) for k in ('nn', 'u', 'c', 's')); self.sc = rs.EmbreeScene(); mc.TriangleMesh(self.sc, self.P, self.F); self.tex = {}

    def hit(self, O, D): h = self.sc.run(O.astype(np.float32).copy(), D.astype(np.float32).copy(), output=1); return h['primID'], h['tfar'], h['u'], h['v']

    def pic(self, f):
        if f not in self.tex: im = Image.open(os.path.join(self.dir, f)); self.tex[f] = np.asarray(im.convert('RGBA'), np.float32) / 255
        return self.tex[f]

    @staticmethod
    def sample(T, uv):
        h, w = T.shape[:2]; x, y = (uv[:, 0] % 1) * w - .5, (uv[:, 1] % 1) * h - .5; i, j = np.floor(x).astype(int), np.floor(y).astype(int); a, b = (x - i)[:, None], (y - j)[:, None]; return (T[j % h, i % w] * (1 - a) + T[j % h, (i + 1) % w] * a) * (1 - b) + (T[(j + 1) % h, i % w] * (1 - a) + T[(j + 1) % h, (i + 1) % w] * a) * b


def shoot(S, view, W, ss, env, leak=False, clay=False, bg=(.055, .068, .09)):
    at, az, el, size = view.split(':'); bone, off = (at.split('+') + ['0,0,0'])[:2]; q = S.bones[bone] + np.array([float(x) for x in off.split(',')]); a, e, size, d = math.radians(float(az)), math.radians(float(el)), float(size), 2.6
    eye = q + d * np.array([math.cos(e) * math.cos(a), math.sin(e), -math.cos(e) * math.sin(a)]); f = unit(q - eye); r = unit(np.cross(f, [0, 1.0, 0])); u = np.cross(r, f); n = W * ss; g = ((np.arange(n) + .5) / n - .5) * size / d; X, Y = np.meshgrid(g, -g); D = unit(f + X[..., None] * r + Y[..., None] * u).reshape(-1, 3); O = np.broadcast_to(eye, D.shape)
    I, t, bu, bv = S.hit(O, D); ok = I >= 0; out = np.broadcast_to(np.array(bg), D.shape).copy(); k = np.nonzero(ok)[0]; I, t, bu, bv = I[k], t[k], bu[k], bv[k]; D = D[k]; P = eye + D * t[:, None]; F = S.F[I]; w = np.stack([1 - bu - bv, bu, bv], 1); lerp = lambda A: (A[F] * (w[..., None] if A.ndim > 1 else w)).sum(1); N = unit(lerp(S.N)); p = S.P[F].astype(float); uvs = S.U[F].astype(float); uv = lerp(S.U); col = lerp(S.C); slot = S.S[F[:, 0]]; M = S.M[I]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; fn = unit(np.cross(e1, e2)); back = (fn * D).sum(1) > 0; N = np.where(back[:, None], -N, N); s1, s2 = uvs[:, 1] - uvs[:, 0], uvs[:, 2] - uvs[:, 0]; sg = np.where(back, -1.0, 1.0)[:, None]; a1, a2 = np.cross(e2, N) * sg, np.cross(N, e1) * sg; T = a1 * s1[:, :1] + a2 * s2[:, :1]; B = a1 * s1[:, 1:] + a2 * s2[:, 1:]; sc = 1 / np.sqrt(np.maximum(np.maximum((T * T).sum(1), (B * B).sum(1)), 1e-30))[:, None]; T, B = T * sc, B * sc
    alb = np.zeros_like(P); ro, me, ao = np.full(len(P), .6), np.zeros(len(P)), np.ones(len(P)); n_ = N.copy(); cloth = np.zeros(len(P), bool); coat = np.zeros(len(P)); V = -D
    for i, m in enumerate(S.L):
        z = np.nonzero(M == i)[0]
        if not len(z): continue
        c = np.broadcast_to(np.array(m['color']), (len(z), 3)).copy(); ro[z], me[z] = m['rough'], m['metal']; cloth[z] = m['mat'] in CLOTH; coat[z] = COAT.get(m['mat'], 0)
        if m['map']:
            x = S.sample(S.pic(m['map']), uv[z])
            if 'paint' in m:
                pal = np.array(m['pal']).reshape(-1, 4, 3)[np.round(slot[z]).astype(int)] if 'pal' in m else np.broadcast_to(np.array(m['paint']), (len(z), 4, 3)); c = pal[:, 0].copy()
                for j in range(3): c += (pal[:, j + 1] - c) * x[:, j:j + 1]
                if m['name'] in GEAR: c = np.array([.021, .022, .025]) * (1 - x[:, 3:]) + c * x[:, 3:]
            else: c = c * x[:, :3] ** 2.2
        if m['orm']: x = S.sample(S.pic(m['orm']), uv[z]); ao[z] = x[:, 0]; ro[z] = x[:, 1] * (m['rough'] or 1); me[z] = x[:, 2] * (m['metal'] if m['metal'] else 1)
        if m['name'] in GEAR: c = c + (np.array([.62, .63, .65]) - c) * me[z, None]
        if m['normal']: x = S.sample(S.pic(m['normal']), uv[z])[:, :3] * 2 - 1; x[:, :2] *= abs(m['nscale']); n_[z] = unit(T[z] * x[:, :1] - B[z] * x[:, 1:2] + N[z] * x[:, 2:3])
        alb[z] = c * col[z, None]
    if clay: alb[:] = .5; me[:] = 0; ro[:] = .5
    ro = np.clip(ro, .05, 1); nv = np.clip((n_ * V).sum(1), .001, 1); R = 2 * nv[:, None] * n_ - V; f0 = .04 * (1 - me[:, None]) + alb * me[:, None]; c0 = np.array([-1, -.0275, -.572, .022]); c1 = np.array([1, .0425, 1.04, -.04]); rr = ro[:, None] * c0 + c1; a4 = np.minimum(rr[:, 0] ** 2, 2.0 ** (-9.28 * nv)) * rr[:, 0] + rr[:, 1]; ab = np.stack([-1.04 * a4 + rr[:, 2], 1.04 * a4 + rr[:, 3]], 1)
    so = np.clip((nv + ao) ** (2.0 ** (-16 * ro - 1)) - 1 + ao, 0, 1)[:, None]; dc = alb * (1 - me[:, None]); L = dc * env.diffuse(n_) * ao[:, None] + env.spec(R, ro) * (f0 * ab[:, :1] + ab[:, 1:]) * so
    sun, sc_ = (unit(np.array([-.45, .72, .52])), np.array([2.1, 1.95, 1.65])) if env.kind == 'day' else (unit(np.array([-.42, .82, .36])), np.array([1.0, .95, .86])); nl = np.clip(n_ @ sun, 0, 1); gl = (N @ sun) > 0; vis = np.zeros(len(P)); z = np.nonzero((nl > 0) & gl)[0]; vis[z] = S.hit(P[z] + N[z] * .0022, np.broadcast_to(sun, (len(z), 3)))[0] < 0; H = unit(sun + V); nh = np.clip((n_ * H).sum(1), 0, 1); vh = np.clip((V * H).sum(1), 0, 1); al = ro ** 2; dd = al ** 2 / (math.pi * (nh ** 2 * (al ** 2 - 1) + 1) ** 2); vv = .5 / np.maximum(nl * np.sqrt(nv ** 2 * (1 - al ** 2) + al ** 2) + nv * np.sqrt(nl ** 2 * (1 - al ** 2) + al ** 2), 1e-4); fr = f0 + (1 - f0) * (1 - vh[:, None]) ** 5
    li = sc_ * (nl * vis)[:, None]; L += li * (dc / math.pi + fr * (dd * vv)[:, None]); cn = N; cv = np.clip((cn * V).sum(1), 0, 1); kk = coat * (1 - sst(.55, .85, ro)); k_ = kk * (.07 + .93 * (1 - cv) ** 5); rf = env.spec(2 * cv[:, None] * cn - V, np.where(coat == .55, .30, .04)); g = np.maximum(rf[:, 1:2], .01); rf = np.where((coat == .55)[:, None], rf * np.minimum(1, 3.2 / g), rf); rf = rf * (.35 + 1.5 * sst(.35, 1.3, rf[:, 1:2])); lm = L.max(1); z = coat > 0; L[z] = (L * ((1 - k_) / (1 + .22 * kk * lm))[:, None] + rf * (k_ * ao)[:, None])[z]; ch = np.clip((cn * H).sum(1), 0, 1); L += sc_ * (vis * kk * (1.3 * ch ** 700 + .025 * ch ** 60))[:, None]
    key = unit(np.array([0, .8, 0]) + V * .45 - r * .45); fo = (n_ * key).sum(1) - (N * key).sum(1); L[cloth] *= ((1 + np.clip(fo * 5, -.6, .7)) * ao)[cloth, None]; rn = np.where(cloth[:, None], N, n_); nvr = np.clip((rn * V).sum(1), 0, 1); rim = np.array([.62, .76, 1.0]); q_ = (1 - nvr) ** 3 * (.45 + .55 * np.clip(rn[:, 1] + .35, 0, 1)); L += rim * (q_ * .55)[:, None] * np.where(cloth[:, None], .55 * (.04 + .96 * alb), .25 + .75 * alb) + alb * rim * .22 * nvr[:, None]
    c = tone(L)
    if leak:                                                                # cloth right above a guard: it comes through
        soft = np.isin(M, [i for i, m in enumerate(S.L) if m['name'] in SOFT]); z = np.nonzero(soft)[0]; o2 = P[z] + D[z] * 1e-4; i2, t2, _, _ = S.hit(o2, D[z]); g2 = np.isin(S.M[np.maximum(i2, 0)], [i for i, m in enumerate(S.L) if m['name'] in GEAR]) & (i2 >= 0) & (t2 < .022); q2 = S.P[S.F[np.maximum(i2, 0)]]; f2 = np.cross(q2[:, 1] - q2[:, 0], q2[:, 2] - q2[:, 0]); g2 &= (f2 * D[z]).sum(1) < 0; c[z[g2]] = [1, 0, 1]; S.leaks = S.__dict__.get('leaks', 0) + int(g2.sum()); S.last = int(g2.sum()) / ss ** 2
    out = tone(out); out[k] = c; return Image.fromarray((out.reshape(W, ss, W, ss, 3).mean((1, 3)) * 255 + .5).astype(np.uint8))


def main():
    a = [x for x in sys.argv[1:] if '=' not in x or ':' in x]; o = dict(x.split('=') for x in sys.argv[1:] if '=' in x and ':' not in x); base, out, views = a[:3]; W, ss = int(o.get('size', 600)), int(o.get('ss', 2)); env = Env(o.get('env', 'shop')); env.kind = o.get('env', 'shop'); L = []
    for b in base.split(','):
        S = Scene(b, o['only'].split(',') if 'only' in o else None, o.get('nobike') == '1')
        for v in views.split():
            im = shoot(S, v, W, ss, env, o.get('leak') == '1', o.get('clay') == '1'); L.append(im)
            if o.get('leak') == '1' and S.last > 3: print(os.path.basename(b), v, 'cloth through a guard:', round(S.last), 'points'); ImageDraw.Draw(im).text((6, 6), f'{os.path.basename(b)} {v}  {round(S.last)}', fill=(255, 255, 0))
    c = int(o.get('cols', min(4, len(L)))); R = Image.new('RGB', (c * (W + 4) - 4, ((len(L) + c - 1) // c) * (W + 4) - 4), 'white'); [R.paste(im, (i % c * (W + 4), i // c * (W + 4))) for i, im in enumerate(L)]; R.save(out, quality=90); print(out, R.size)


if __name__ == '__main__': main()
