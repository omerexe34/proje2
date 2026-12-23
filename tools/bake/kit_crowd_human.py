"""Spectators, part 3a: real skin. Heads with necks, hands, bare arms and bare legs come from tools/human (public-domain anatomy, any age, sex and build); here they are put
on the bones of the figure and painted: colour as a function of the place on the average person, so that brows, lips, lashes, red cheeks and beard shadow sit where they belong.

Body axes as everywhere in kit_crowd_*: X forward, Y to the person's left, Z up. Head space (hair, hats): the same axes, origin at the base of the skull, metres for a person of 1.80 m."""
import math, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'human'))
import human as H  # noqa: E402
import marks as MK  # noqa: E402
import pose as PO  # noqa: E402
from kit_crowd_body import BI, BONES, F32, V, lbs, nrm, step  # noqa: E402
from look import lin  # noqa: E402
from noise import cells, fbm  # noqa: E402

# names used in the cast → poses of tools/human
HANDS = dict(open='open', wave='wave', fist='fist', relax='relaxed', point='point', hold='hold', thumb='thumb_up',
             flat=dict(fingers=[(3, 6, 4), (2, 5, 4), (3, 6, 4), (5, 7, 5)], spread=(-3, 0, 3, 7), thumb=(-4, 4, 6, 4)),
             phone=dict(fingers=[(30, 48, 26), (34, 52, 28), (38, 54, 30), (44, 54, 32)], spread=(-2, 0, 2, 4), thumb=(24, 10, 14, 10)),
             rail=dict(fingers=[(44, 50, 26), (46, 52, 28), (48, 52, 28), (50, 50, 28)], spread=(-2, 0, 2, 5), thumb=(18, 12, 14, 12)),
             glass=dict(fingers=[(38, 46, 24), (42, 50, 26), (52, 62, 34), (60, 66, 36)], spread=(-1, 0, 2, 4), thumb=(34, 18, 16, 12)),
             shell=dict(fingers=[(20, 22, 12), (20, 24, 13), (22, 25, 14), (24, 26, 15)], spread=(-3, -1, 1, 3), thumb=(-6, 2, 8, 6)))


def between(Ra, Rb, w):
    """Rotations on the way from Ra to Rb (matrices (3, 3) or (n, 3, 3)), w per point."""
    Ra = np.broadcast_to(Ra, (len(w), 3, 3)); Rb = np.broadcast_to(Rb, (len(w), 3, 3)); r = Rot.from_matrix(np.einsum('nji,njk->nik', Ra, Rb)).as_rotvec(); return np.einsum('nij,njk->nik', Ra, Rot.from_rotvec(r * w[:, None]).as_matrix())


un = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)          # every row to length 1 (nrm: one vector)


def ap(R, v): return np.einsum('nij,nj->ni', R, v) if R.ndim == 3 else v @ R.T


class Real:
    """One real person on the bones of a Figure. who = dict(sex, age, muscle, weight, look, …) for tools/human; mood; hands = dict(L=name, R=name)."""
    def __init__(s, fig, who, mood=None, hands=None, gaze=None, size=1.03):
        w = dict(who); s.fig = fig; s.k = fig.s; s.g = fig.s * size; s.sex = w.pop('sex', 'm'); s.age = w.pop('age', 30); s.h = h = H.Human(s.sex, s.age, height=fig.r.height, mood=dict(mood or {}), **w); s.hands = hands or {}
        spec = {f'hand_{a.lower()}': HANDS.get(n, n) if isinstance(n, str) else n for a, n in s.hands.items()}; s.pts = h.posed(**spec) if spec else h.points; head = dict(eyes=gaze) if gaze else {}; s.pts = PO.apply(h, head, s.pts) if head else s.pts; s.Z = H.zup(s.pts); m = h.marks(s.pts); s.m = {k: H.zup(v) if np.ndim(v) else v for k, v in m.items()}
        e = (s.m['eye_l'] + s.m['eye_r']) / 2; a = (s.m['ear_hole_l'] + s.m['ear_hole_r']) / 2; s.o = np.array([a[0] + .004 * s.k, 0, e[2] - .1205 * s.k])           # rest place of the base of the skull
        s.F = h.data() if hasattr(h, 'data') else H.data()

    # ---- places
    def local(s, Z): return (Z - s.o) / s.k                                          # rest pose, axes z up → head space
    def head_out(s, L):
        """Head space → pose; the neck follows spine, neck and head as the clothes do."""
        X = s.fig.J0['head'] + L * s.g; z = L[:, 2] + .28 * np.maximum(L[:, 0] - .0, 0) + .10 * np.maximum(-L[:, 0] - .02, 0); hd = step(-.055, .040, z); ch = 1 - step(-.150, -.060, z); W = np.zeros((len(L), len(BONES))); W[:, BI['head']] = hd; W[:, BI['chest']] = ch * (1 - hd); W[:, BI['neck']] = (1 - ch) * (1 - hd); return lbs(X, W, s.fig.at(1)[1])
    def rigid(s, L): o, R = s.fig.head_frame(); return L * s.g @ R.T + o

    # ---- head
    def head(s, sub=1, down=-.250):
        """→ fine mesh (V, T), colour coordinates Q, light shell (V, T, keep) with closed lids and mouth, all in the pose."""
        h, d = s.h, H.data(); m = h.mesh('bust', sub); m = H.Mesh(m.M, m.f, m.uv, m.fuv, m.at(s.pts), m.part); L = s.local(H.zup(m.v)); r = np.hypot(L[:, 0] + .012, L[:, 1]); ok = (L[:, 2] > down) & ((L[:, 2] > -.075) | (r < .168)); m = m.pick(ok[m.f].all(1)); L = s.local(H.zup(m.v)); low = step(-.085, -.135, L[:, 2]); L[:, :2] = (L[:, :2] - [-.02, 0]) * (1 - .10 * low)[:, None] + [-.02, 0]; F = m.tri()[0]
        P = m.canon; a = {k: m.at(v) for k, v in MK.fields().items()}; w = MK.masks_at(P * 1000, a); keep = MK.keep(m); V_ = s.head_out(L); s.L = L; Q = dict(P=P, kind=np.zeros(len(P)), ang=np.zeros(len(P)), **{'f_' + k: v for k, v in a.items()}); s.skin = (V_, F, w, P); Vs, Ts, Qs = [V_], [F], [Q]; n = len(V_)
        empty = lambda c, kind, ang: dict(P=c, kind=np.full(len(c), float(kind)), ang=ang, **{'f_' + k: np.zeros(len(c)) for k in a})
        for S in 'lr':
            q = h.mesh('eye_' + S, 1); q = H.Mesh(q.M, q.f, q.uv, q.fuv, q.at(s.pts), q.part); c = s.m['eye_' + S]; g = nrm(s.m['pupil_' + S] - c); z = H.zup(q.v); u = un(z - c); up = nrm(V(0, 0, 1) - g * g[2]); sd = np.cross(up, g); X = np.stack([u @ sd, u @ up, u @ g], 1); Vs.append(s.head_out(s.local(z))); Ts.append(q.tri()[0] + n); n += len(z); Qs.append(empty(X, 1, np.degrees(np.arccos(np.clip(u @ g, -1, 1)))))
        for part, kind in (('teeth', 2), ('tongue', 3), ('mouth', 4)): q = h.mesh(part, 0 if part == 'mouth' else 1); q.v = q.at(s.pts); z = H.zup(q.v); z = z + (V(.0012, 0, -.0030) * s.k * (q.canon[:, 1] > .6615)[:, None] if kind == 2 and s.h.mood else 0); Vs.append(s.head_out(s.local(z))); Ts.append(q.tri()[0] + n); n += len(z); Qs.append(empty(q.canon, kind, np.zeros(len(z))))          # (the upper teeth show a little more than in the source: that is what makes a laugh readable from afar)
        fine = np.concatenate(Vs), np.concatenate(Ts), {k: np.concatenate([q[k] for q in Qs]) for k in Qs[0]}
        # shell: the skin, with a lid opening closed by a piece of the eyeball and a mouth closed a little behind the lips
        import uvs; SV, ST, SK, n = [V_], [F], [keep], len(V_); lp = [np.array(l) for l in uvs.loops(m.f)]; ec = {S: s.head_out(s.local(s.m['eye_' + S][None]))[0] for S in 'lr'}; er = s.m['eye_radius'] * size_of(s); s.lids = []
        for l in lp:
            c = P[l].mean(0) * 1000
            if len(l) > 200 or c[1] < 600: continue                                       # the outer border
            C = V_[l].mean(0); eye = abs(c[0]) > 18 and c[1] > 700; rings = [V_[l]]
            if eye: S = 'l' if c[0] > 0 else 'r'; f = nrm(s.rigid(s.local(s.m['pupil_' + S][None])) - s.rigid(s.local(s.m['eye_' + S][None])))[0]; top = ec[S] + f * er * 1.02
            else: S = ''; f = nrm(s.fig.head_frame()[1] @ V(1, 0, -.1)); top = C - f * .010 * s.k
            if not eye: s.mouth = (C, f, V_[l])                                            # for the bake, which looks at it straight from the front
            for t in (.35, .7, 1.0):
                q = V_[l] + (top - V_[l]) * t
                if eye: q = ec[S] + un(q - ec[S]) * er * 1.012
                else: q = q - f * .007 * s.k * math.sin(t * math.pi / 2) * 0
                rings.append(q if t < 1 else top[None])
            idx = [l]; o = n
            for q in rings[1:]: SV.append(q); SK.append(np.full(len(q), .62 if eye else .45)); idx.append(np.arange(o, o + len(q))); o += len(q)
            n = o; k = len(l); T_ = []
            for a_, b_ in zip(idx[:-1], idx[1:]):
                for i in range(k):
                    j = (i + 1) % k
                    if len(b_) > 1: T_ += [(a_[i], a_[j], b_[j]), (a_[i], b_[j], b_[i])]
                    else: T_.append((a_[i], a_[j], b_[0]))
            T_ = np.array(T_); ref = np.cross(np.concatenate(SV)[T_[:, 1]] - np.concatenate(SV)[T_[:, 0]], np.concatenate(SV)[T_[:, 2]] - np.concatenate(SV)[T_[:, 0]]).sum(0)
            if ref @ f < 0: T_ = T_[:, ::-1]
            ST.append(T_)
        return fine, (np.concatenate(SV), np.concatenate(ST), np.concatenate(SK))

    # ---- arms and hands
    def _joint(s, k): return H.zup(s.pts[H.data()['joint'][k]])
    def arm(s, S, bare=.12, sub=1):
        """Skin of one arm from `bare` (metres of the arm above the wrist that are needed) to the finger tips → V, T, Q, share along the arm."""
        fig, a = s.fig, S.lower(); m = H.part('arm_' + a, sub); m = H.Mesh(m.M, m.f, m.uv, m.fuv, m.at(s.pts), m.part); Z = H.zup(m.v); P = m.canon; j = s._joint; s0, e0, w0 = j(f'{a}-shoulder'), j(f'{a}-elbow'), j(f'{a}-hand'); s1, e1, w1 = fig.J1['upperArm' + S], fig.J1['foreArm' + S], fig.J1['hand' + S]
        hd = PO.Hand(s.h, a, s.pts); R0 = np.stack([H.zup(hd.x), H.zup(hd.y), H.zup(hd.z)], 1); X, Y, Zb = fig.grip[S]; R1 = np.stack([X, Y, Zb], 1); Rh = R1 @ R0.T
        if np.linalg.det(Rh) < 0: R1 = np.stack([X, -Y, Zb], 1); Rh = R1 @ R0.T
        u0, a0, u1, a1 = nrm(w0 - e0), nrm(s0 - e0), nrm(w1 - e1), nrm(s1 - e1); l0, l1, b0, b1 = (np.linalg.norm(x) for x in (w0 - e0, w1 - e1, s0 - e0, s1 - e1)); n0 = nrm(np.cross(u0, a0)); n1 = np.cross(u1, a1); pole = fig._pole['upperArm' + S]
        n1 = nrm(n1) if np.linalg.norm(n1) > .12 else nrm(np.cross(u1, nrm(s1 - e1 - pole * .4))); fr = lambda u, n: np.stack([u, n, np.cross(u, n)], 1); Re = fr(u1, n1) @ fr(u0, n0).T; Ru = fr(a1, n1) @ fr(a0, n0).T; q0, q1 = Re @ R0[:, 2], R1[:, 2]; q0, q1 = nrm(q0 - u1 * (q0 @ u1)), nrm(q1 - u1 * (q1 @ u1)); tw = math.atan2(np.cross(q0, q1) @ u1, q0 @ q1)
        ks = .5 + .5 * l1 / l0; D = Z - e0; t = D @ u0 / l0; tu = D @ a0 / b0; up = tu > np.maximum(t, 0) * 1.0; tau = step(.05, .98, t); Rf = np.einsum('nij,jk->nik', Rot.from_rotvec(u1[None] * (tw * tau)[:, None]).as_matrix(), Re); ax = D @ u0; per = D - ax[:, None] * u0
        fore = e1 + ap(Rf, per * ks + (ax * l1 / l0)[:, None] * u0); we = step(.10, -.14, t) * (tu > -.2); ax2 = D @ a0; per2 = D - ax2[:, None] * a0; Re_ = between(np.broadcast_to(Re, (len(Z), 3, 3)), Ru, we); el = e1 + ap(Re_, D * ks); upper = e1 + (per2 * ks + (ax2 * b1 / b0)[:, None] * a0) @ Ru.T
        wh = step(.93, 1.05, t); hand_ = w1 + ap(between(Rf, Rh, wh), (Z - w0) * ks); k = step(.80, .93, t)[:, None]; out = fore * (1 - k) + hand_ * k; k = (step(.32, .10, t) * 1.0)[:, None]; k = np.where((tu > .12)[:, None], 1, k); out = out * (1 - k) + el * k; k = step(.16, .34, tu)[:, None]; out = out * (1 - k) + upper * k
        along = np.where(tu > np.maximum(t, 0), .53 * (1 - np.clip(tu, 0, 1)), .53 + .47 * np.clip(t, 0, 1)); dist = np.where(tu > np.maximum(t, .02), l1 + tu * b1, (1 - t) * l1); keep_ = dist < bare; F = m.tri()[0]; F = F[keep_[F].all(1)]; u, i = np.unique(F, return_inverse=True); W = {k: m.at(v)[u] for k, v in MK.fields().items() if k in ('src_fingernails', 'palm')}; J = H.data()['P']; jo = H.data()['joint']; kn = np.zeros(len(u))
        for f in range(1, 6):
            for b, w_ in ((1, .8), (2, .7), (3, .55)): kn = np.maximum(kn, w_ * np.exp(-((P[u] - J[jo[f'{a}-finger-{f}-{b}']] * .1) ** 2).sum(1) / .0085 ** 2))
        tip = np.min([np.linalg.norm(P[u] - J[jo[f'{a}-finger-{f}-4']] * .1, axis=1) for f in range(1, 6)], 0); Q = dict(P=P[u], palm=np.clip(W['palm'], 0, 1), nail=W['src_fingernails'], knuckle=kn, tip=step(.022, .004, tip)); return out[u], i.reshape(-1, 3), Q, along[u], t[u]

    def leg(s, S, top=.0, sub=1):
        """Bare leg from the middle of the thigh (top: metres above the knee) to the ankle → V, T, Q."""
        fig, a = s.fig, S.lower(); m = H.part('leg_' + a, sub); m = H.Mesh(m.M, m.f, m.uv, m.fuv, m.at(s.pts), m.part); Z = H.zup(m.v); j = s._joint; h0, k0, a0 = j(f'{a}-upper-leg'), j(f'{a}-knee'), j(f'{a}-ankle'); h1, k1, a1 = fig.J1['thigh' + S], fig.J1['shin' + S], fig.J1['foot' + S]; pk = fig._pole['thigh' + S]; fr = lambda u, f: (lambda f: np.stack([u, f, np.cross(u, f)], 1))(nrm(f - u * (f @ u)))
        ut0, us0, ut1, us1 = nrm(h0 - k0), nrm(a0 - k0), nrm(h1 - k1), nrm(a1 - k1); X = V(1, 0, 0); Rt = fr(ut1, pk) @ fr(ut0, X).T; Rs = fr(us1, pk) @ fr(us0, X).T; D = Z - k0; t, tu = D @ us0 / np.linalg.norm(a0 - k0), D @ ut0 / np.linalg.norm(h0 - k0); ks = np.linalg.norm(a1 - k1) / np.linalg.norm(a0 - k0); kt = np.linalg.norm(h1 - k1) / np.linalg.norm(h0 - k0); w = step(.16, -.16, t); R = between(np.broadcast_to(Rs, (len(Z), 3, 3)), Rt, w); sc = ks + (kt - ks) * w; out = k1 + ap(R, D * sc[:, None]); ok = (tu * np.linalg.norm(h1 - k1) < top + .02) & (t < 1.06); F = m.tri()[0]; F = F[ok[F].all(1)]; u, i = np.unique(F, return_inverse=True); return out[u], i.reshape(-1, 3), dict(P=m.canon[u], t=t[u])


def size_of(s): return s.g / s.k


# ---------------------------------------------------------------------------------------------------- painting
def L3(a, b, t): return a + (np.asarray(b, F32) - a) * np.clip(t, 0, 1).astype(F32)[:, None]


def face_colour(skin='#c99a78', hair='#2a1c14', lips='', brow=1.0, beard=0.0, stubble=0.0, scalp=1.0, iris='#4a2f1c', age=30, woman=0.0, freckles=0.0, makeup=0.0, seed=1, glasses='', grey=0.0, line=0.0, bald=0.0):
    """colour(Q, X, N) for the fine mesh of Real.head(). beard, stubble: hair and shadow on cheeks and chin; scalp: how far the skin under the hair takes its colour; line: lowers or lifts the hair line (mm)."""
    c0, ch = lin(skin), lin(hair); lum = float(c0.mean()); lipc = lin(lips) if lips else c0 * np.array((1.02 - .10 * woman, .60 - .10 * woman, .58 - .06 * woman)); ic = lin(iris); old = np.clip((age - 38) / 34, 0, 1); ch = ch * (1 - .75 * grey) + np.array((.40, .39, .37)) * .75 * grey; hb = ch * .8
    def f(Q, X, N):
        P = np.asarray(Q['P'], F32); n = len(P); kind = np.asarray(Q['kind']); c = np.tile(c0, (n, 1)).astype(F32); h = np.zeros(n, F32); ro = np.full(n, .54, F32); em = np.zeros(n, F32); s_ = kind < .5
        if s_.any():
            p = P[s_]; mm = p * 1000; a = {k[2:]: np.asarray(v)[s_] for k, v in Q.items() if k.startswith('f_')}; w = MK.masks_at(mm, a); g1 = fbm(p, 70, 3, .6, seed); g2 = fbm(p, 24, 2, .5, seed + 4); x, y, z = np.abs(mm[:, 0]), mm[:, 1], mm[:, 2]; q = np.tile(c0, (len(p), 1)).astype(F32)
            red = np.array((1.08, .78, .72), F32); q = q * np.array((1.0, .95, .90), F32) * (.88 + .12 * g1 + .10 * g2)[:, None]; q = L3(q, q * np.array((1.05, 1.02, .93), F32), .6 * w['forehead']); q = L3(q, q * red, np.clip(.62 * w['cheeks'] * (1 + .3 * woman) + .60 * w['nose'] + .60 * w['ears'] + .25 * w['chin'] + .25 * w['lids'] + .20 * w['neck'] * g2, 0, .9))
            q = q * (1 - (.16 + .10 * old) * w['under_eye'] - .10 * w['folds'] * (.4 + old))[:, None]; q = L3(q, q * np.array((.72, .55, .55), F32), .75 * w['nostrils'])
            if old > .15:                                                            # lines of a long life: forehead, crow's feet, spots
                f1 = np.exp(-(((y - 762 + .010 * x * x * .1) % 9.0) - 4.5) ** 2 / 1.1) * step(757, 762, y) * step(788, 781, y) * step(46, 30, x) * (z > 90); cr = np.exp(-((np.abs(y - 727 - (x - 47) * .0) - (x - 45) * .30) / 1.3) ** 2) * step(46, 50, x) * step(64, 57, x) * (z > 60); q = q * (1 - .26 * old * np.maximum(f1, cr))[:, None]; sp, _, r_, _ = cells(p.astype(F32), .013, .9, seed + 6); q = L3(q, q * np.array((.74, .62, .52), F32), .55 * old * (sp < .0022) * (r_ > .55) * (z > 40)); h_ = -.0004 * old * np.maximum(f1, cr)
            else: h_ = np.zeros(len(p), F32)
            if freckles: sp, _, r_, _ = cells(p.astype(F32), .0055, .9, seed + 7); q = L3(q, q * np.array((.80, .62, .48), F32), freckles * (sp < .0011) * np.clip(w['cheeks'] + .8 * w['nose'] + .4 * w['nose_bridge'], 0, 1) * (r_ > .35))
            st = fbm(np.stack([p[:, 0] * 300, p[:, 1] * 70, p[:, 2] * 90], 1).astype(F32), 1.0, 2, .5, seed + 2)
            if stubble: q = L3(q, q * (.42 + .3 * lum) * np.array((.92, 1.0, 1.06), F32), stubble * np.maximum(w['beard'], .95 * w['moustache']) * (.62 + .5 * st))
            if beard: q = L3(q, hb * (.55 + .8 * st)[:, None], np.clip(np.maximum(w['beard'], w['moustache']) * 1.5 - .25, 0, 1) * beard * (.75 + .5 * st))
            lp = w['lips']; q = L3(q, lipc * (.88 + .24 * g1)[:, None], .92 * lp); q = L3(q, q * .80, .5 * w['lip_upper']); ro_ = np.where(lp > .5, .36, .52).astype(F32); ro_ = np.where(w['nose'] > .4, .46, ro_)
            q = q * (1 - .10 * w['lids'] * (w['lid_edge'] < .5))[:, None]
            if makeup: q = L3(q, q * np.array((.80, .62, .60), F32), .45 * makeup * w['lid_up'] * (1 - w['lid_edge']))
            al = w['brow_along']; b = w['brows'] * np.interp(al, [0, .10, .30, .75, 1], [.45, .85, 1, .9, .55]); q = L3(q, (hb * .75 + .25 * c0 * np.array((.55, .42, .36)))[None] * (.70 + .5 * st)[:, None], np.clip(b * brow * (.42 + .62 * st), 0, .86)); e = w['lash_line'] * np.where(w['lid_up'] > .5, 1.0, .40 + .25 * makeup); q = L3(q, np.array((.012, .008, .007)), np.clip(e * (.90 + .15 * woman), 0, .95)); wl = w['lid_edge'] * (w['lash_line'] < .35) * (w['lid_up'] < .5); q = L3(q, c0 * np.array((1.05, .70, .66), F32), .6 * wl)
            sc = (1 - bald * (1 - .10 - .90 * step(772, 750, y) * step(62, 38, z))) * np.clip(step(-2 + line, 9 + line, w['hair_edge']) * step(.5, .15, a['src_ears']) * (y > 640), 0, 1) * (np.asarray(1 - w['neck']) > .02) * scalp; q = L3(q, ch * (.55 + .6 * st)[:, None], np.clip(sc * (.86 + .3 * (st - .5)), 0, .96)); ro_ = np.where(sc > .5, .7, ro_)
            if glasses:                                                               # (the frame is geometry, here only its shade)
                pass
            c[s_], h[s_], ro[s_] = q, h_ + .0004 * (g1 - .5) - .0006 * b * 0, ro_
        e_ = np.abs(kind - 1) < .5
        if e_.any():
            p = P[e_]; an = np.asarray(Q['ang'])[e_]; az = np.arctan2(p[:, 1], p[:, 0]); r = an / 24.5 / 1.10; fi = fbm(np.stack([np.cos(az) * 3, np.sin(az) * 3, r * 1.2], 1).astype(F32), 1.6, 2, .5, 3); q = np.tile(lin('#efe8e0'), (len(p), 1)); q = q * (1 - .30 * step(38, 62, an))[:, None]; q = L3(q, q * np.array((1.0, .80, .76)), .5 * step(40, 60, an)); iris_ = ic * (.55 + 1.1 * fi * step(.25, .75, r))[:, None]; iris_ = iris_ * (1 - .65 * step(.78, 1.0, r))[:, None]; q = np.where((r < 1)[:, None], iris_, q); q = np.where((r < .44)[:, None], np.array((.004, .004, .005)), q); gl = np.hypot(p[:, 0] - .15, p[:, 1] - .20); q = np.where((gl < .115)[:, None], .9, q); q = q * (1 - .42 * step(.12, .42, p[:, 1]))[:, None]; c[e_] = q; ro[e_] = .12; em[e_] = np.where(gl < .10, .35, 0)
        t_ = np.abs(kind - 2) < .5
        if t_.any(): p = P[t_] * 1000; gum = 0 * p[:, 0]; c[t_] = lin('#f3ebdc') * (1 - .20 * np.clip(np.abs(p[:, 0]) / 24, 0, 1))[:, None]; ro[t_] = .25; em[t_] = .30
        g_ = kind > 2.5
        if g_.any(): c[g_] = np.where((kind[g_] < 3.5)[:, None], lin('#b5564f'), lin('#5a1f1b')); ro[g_] = .4; em[g_] = 0
        return np.clip(c, .003, .9), h, ro, em
    return f


def hand_colour(skin='#c99a78', age=30, seed=1, polish='', hairy=0.0, hair='#2a1c14'):
    c0 = lin(skin); old = np.clip((age - 38) / 34, 0, 1); nc = lin(polish) if polish else None
    def f(Q, X, N):
        p = np.asarray(Q['P'], F32); g = fbm(p, 60, 3, .6, seed); q = c0 * (.93 + .14 * g)[:, None]; red = np.array((1.06, .76, .70), F32); q = L3(q, q * np.array((1.14, .96, .92), F32), .85 * Q['palm']); q = L3(q, q * red, np.clip(.55 * Q['knuckle'] * (1 - .5 * Q['palm']) + .40 * Q['tip'], 0, .8)); q = q * (1 - .30 * Q['knuckle'] * (np.abs(fbm(p, 400, 1, .5, 3) - .5) < .06) * (1 - Q['palm']))[:, None]
        if old > .2: sp, _, r_, _ = cells(p, .012, .9, seed + 6); q = L3(q, q * np.array((.76, .64, .54), F32), .6 * old * (sp < .0020) * (r_ > .5) * (1 - Q['palm'])); vn = np.abs(fbm(p, 55, 1, .5, 8) - .5); q = L3(q, q * np.array((.86, .92, .98), F32), .5 * old * step(.05, .01, vn) * (1 - Q['palm']))
        if hairy: st = fbm(np.stack([p[:, 0] * 120, p[:, 1] * 420, p[:, 2] * 420], 1).astype(F32), 1.0, 2, .5, 5); up = step(.98, .80, 0 * p[:, 0] + .9); q = L3(q, lin(hair), hairy * .5 * step(.56, .70, st) * (1 - Q['palm']) * (Q['tip'] < .1) * (Q['knuckle'] < .2))
        nl = np.asarray(Q['nail']) > .5; q = np.where(nl[:, None], nc if nc is not None else q * np.array((1.12, .98, .97), F32) + .035, q); return np.clip(q, .004, .85), (g - .5) * .0005, np.where(nl, .25, .52).astype(F32)
    return f


def leg_colour(skin, socks=None, sock_top=.62, age=30, seed=1, stocking=None):
    c0 = lin(skin); s0 = lin(socks) if socks else None; k0 = lin(stocking) if stocking else None
    def f(Q, X, N):
        p = np.asarray(Q['P'], F32); t = np.asarray(Q['t']); g = fbm(p, 45, 3, .6, seed); q = c0 * (.90 + .18 * g)[:, None]; kn = np.exp(-(t / .10) ** 2); q = L3(q, q * np.array((1.04, .84, .78), F32), .5 * kn); r = np.full(len(p), .55, F32); h = 0 * g
        if k0 is not None: q = np.tile(k0, (len(p), 1)) * (.9 + .2 * g)[:, None]; r[:] = .7
        if s0 is not None: rb = np.sin(np.arctan2(p[:, 0] - np.where(p[:, 0] > 0, .16, -.16), p[:, 2]) * 46); so = t > sock_top; q = np.where(so[:, None], s0 * (.86 + .14 * rb * (t < sock_top + .16))[:, None], q); r = np.where(so, .9, r); h = h + so * (.0016 + .0006 * rb)
        return np.clip(q, .004, .85), h, r.astype(F32)
    return f
