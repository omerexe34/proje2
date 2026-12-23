"""The sheet by which tools/human is judged: five people from the front, three quarters and the side, eyes and ear from near, hands open, relaxed, closed round a bar, as a fist.

    bash tools/make.sh people m24,f23 [S=1024]          → tmp/made/people_<who>.jpg, people_<who>_uv.jpg (at home through tmp/ekip/slot.sh; two people take about a minute)
    bash tools/make.sh people hands                     → tmp/made/people_hands.jpg
Everybody here is an example of how to call human.py and paint.py."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human as H, paint, pose, preview

WHO = dict(
    m24=dict(h=dict(sex='m', age=24, height=1.78), skin=dict(tone='#d2a283', hair='#2a1c13', scalp=1., beard=.2), iris='#4b3120'),
    f23=dict(h=dict(sex='f', age=23, height=1.67), skin=dict(tone='#dcae90', hair='#3a2417', scalp=1.), iris='#5a3b22'),
    m32=dict(h=dict(sex='m', age=32, height=1.88, muscle=.7, weight=.68), skin=dict(tone='#cf9f7f', hair='#241811', scalp=1., beard=1., red=1.1, brows=dict(thick=1.15)), iris='#3d281a'),
    m62=dict(h=dict(sex='m', age=62, height=1.70, muscle=.5, weight=.66), skin=dict(tone='#c8977a', hair='#7d766f', scalp=.9, beard=.3, red=1.2, brows=dict(thick=1.2)), iris='#4b3120'),
    f58=dict(h=dict(sex='f', age=58, height=1.60, muscle=.45, weight=.70), skin=dict(tone='#d6a88b', hair='#5a4a40', scalp=.9, red=1.1), iris='#5a3b22'))


def person(k, S=1024):
    q = WHO[k]; h = H.Human(**q['h']); w = h.sex < .5; hair = q['skin']['hair']
    h.pic = dict(head=paint.skin(h, 'head', S, **q['skin']), eye=paint.eye(512, q['iris'], age=h.age), up=paint.lash(384, True, '#120d0a', length=1. if w else .8), low=paint.lash(384, False, '#1c1510', length=.9 if w else .7), mouth=paint.flesh(h, 'mouth', 256), sockets=paint.flesh(h, 'sockets', 256), tongue=paint.flesh(h, 'tongue', 256), teeth=paint.teeth(512)); return h


def things(h, p=None, sub=1):
    """A whole painted head for preview.sheet()."""
    p = h.points if p is None else p; P = h.pic; q = lambda k, n: H.part(k, n).shaped(p); s = P['head']; L = [dict(mesh=q('head', sub), color=s['color'], rough=s['rough'], height=s['height']), dict(mesh=q('eyes', 2), color=P['eye'], kind='eye', rough=.1), dict(mesh=q('teeth', 1), color=P['teeth']['color'], kind='plain', rough=.25)]
    return L + [dict(mesh=q(k, 1), color=P[k]['color'], rough=.3) for k in ('sockets', 'mouth', 'tongue')] + [dict(mesh=q(f'lash_{a}_{b}', 0), color=P[a], kind='hair', rough=.5) for a in ('up', 'low') for b in 'lr']


def head(k, S):
    from PIL import Image
    t = time.time(); h = person(k, S); print(k, 'painted in', round(time.time() - t, 1), 's', flush=True); m = h.marks(); e = (m['eye_l'] + m['eye_r']) / 2; T = things(h); a = e + (0, -.020, -.06); Image.fromarray((h.pic['head']['color'] * 255 + .5).astype(np.uint8)).save(f'tmp/made/people_{k}_uv.jpg', quality=90)
    preview.sheet([[dict(things=T, yaw=0, at=a, span=.27), dict(things=T, yaw=35, pitch=3, at=a, span=.27), dict(things=T, yaw=90, at=e + (0, -.02, -.075), span=.27)], [dict(things=T, yaw=12, at=e + (.012, -.004, 0), span=.095), dict(things=things(h, h.shapes(smile=.6)), yaw=-25, pitch=2, at=a, span=.25), dict(things=T, yaw=115, at=m['ear_hole_l'], span=.16)], [dict(things=things(h, h.shapes(grin=.8)), yaw=15, at=a, span=.25), dict(things=things(h, h.shapes(laugh=.8)), yaw=-15, at=a, span=.25), dict(things=things(h, h.shapes(shout=.8, brows_down=.4)), yaw=0, at=a, span=.25)]], f'tmp/made/people_{k}.jpg', size=(560, 640), samples=6)


def hands(S):
    from human import nrm
    rows = []
    for k in ('m24', 'f58'):
        q = WHO[k]; h = H.Human(**q['h']); s = paint.skin(h, 'forearm_l', S, tone=q['skin']['tone'], hair=q['skin']['hair']); r = []; r2 = []
        for n in ('open', 'relaxed', 'point', 'fist', 'grip'):
            p = h.posed(hand_l=n); m = H.part('forearm_l', 1).shaped(p); H_ = pose.Hand(h, 'l', h.points); x, y, z = H_.x, H_.y, H_.z; T = [dict(mesh=m, color=s['color'], rough=s['rough'], height=s['height'])]
            if n == 'grip': _, mid, ax = pose.grip(h, 'l'); T.append(dict(mesh=rod(mid, ax, .016, .15), color='#22252a', kind='plain', rough=.6))
            for L, up in ((r, z), (r2, -z)):                                      # from the back and from the palm, fingers up
                X = np.cross(x, up); Q = np.stack([X, x, up]); TT = [dict(t, mesh=turned(t['mesh'], Q)) for t in T]; at = Q @ (H_.w + x * .055); L.append(dict(things=TT, yaw=20, pitch=10, at=at, span=.27))
        rows += [r, r2]
    preview.sheet(rows, 'tmp/made/people_hands.jpg', size=(330, 420), samples=6)


def turned(m, Q): import copy; m = copy.copy(m); m.v = m.v @ Q.T; return m


def rod(mid, ax, r, length, n=24):
    """A bar as a Mesh, to try hands on."""
    a = np.arange(n) / n * 2 * np.pi; f = H.nrm(np.cross(ax, (.3, .8, .5))); g = np.cross(ax, f); c = np.cos(a)[:, None] * f + np.sin(a)[:, None] * g; v = np.concatenate([mid - ax * length / 2 + c * r, mid + ax * length / 2 + c * r]); i = np.arange(n); j = (i + 1) % n; F = np.stack([i, j, j + n, i + n], 1); m = H.Mesh(None, F, np.zeros((2 * n, 2)), F.copy()); m.v = v; return m


if __name__ == '__main__':
    os.makedirs('tmp/made', exist_ok=True); names = [a for a in sys.argv[1:] if '=' not in a]; S = int(dict(a.split('=') for a in sys.argv[1:] if '=' in a).get('S', 1024)); L = ','.join(names or ['all']).split(','); L = list(WHO) + ['hands'] if L == ['all'] else L
    for k in L: hands(S) if k == 'hands' else head(k, S)
