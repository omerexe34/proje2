"""Folk, all together: bakes the people and the dog who run after the rider → assets/models/folk_*.glb (read by src/render/folk.js).

  nice env NUMBA_NUM_THREADS=2 python tools/bake/folk.py dayi|teyze|kopek [fast]        (numpy, numba, embreex, scikit-image, bpy; 2-4 minutes each)

folk_kit.py: bones, light mesh, pictures, file · folk_people.py: Dayı, Teyze, slipper, stool, tea · folk_dog.py: the dog. `fast`: coarse cloth, to look at.
The slipper of the shots is not a file of its own: folk.js cuts it out of Dayı's mesh (everything that hangs on the bone slipR)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'blender')); OUT = os.path.join(HERE, '..', '..', 'assets', 'models')


def clay(p, parts, skins, tiles, path):
    """The fine figure before anything is baked: whole from three sides, the head from four, both hands."""
    from kit_crowd_view import clay as draw; from kit_crowd_body import vnormals; L = []
    for q in parts:
        if q.name not in ('stool', 'glass'): L.append((q.V, q.T, np.asarray(q.colour(q.Q, q.V, vnormals(q.V, q.T))[0], float)))
    for k in skins: im = tiles[k.tile].color; S = im.shape[0]; uv = np.zeros((len(k.V), 2)); uv[k.T] = k.uvc; L.append((k.V, k.T, im[np.clip(((1 - uv[:, 1]) * S).astype(int), 0, S - 1), np.clip((uv[:, 0] * S).astype(int), 0, S - 1)].astype(float)))
    h = p.a.HJ + [.02, 0, .10]; b = path.rsplit('.', 1)[0]; draw(L, b + '_all.png', ((3.4, 1.7, 1.3), (.3, 3.7, 1.2), (-3.2, -1.8, 1.4)), (0, 0, .78), 30, (430, 800)); draw(L, b + '_head.png', [tuple(h + np.array(v) * .95) for v in ((1, .0, .02), (.75, .65, .05), (0, 1, .05), (-.8, -.55, .25))], tuple(h), 26, (420, 480))
    w = p.a.hand; at = (w['L']['w1'] * 1 + [0, 0, -.05]); draw(L, b + '_hand.png', [tuple(at + np.array(v) * .6) for v in ((.7, .7, .1), (.9, -.45, .1), (-.5, .85, .1))], tuple(at), 26, (420, 420))


def main(name, fast=False, out=None):
    import folk_kit as FK
    if name == 'kopek':
        import folk_dog as D; d = D.Dog(); extras = d.extras(); parts, rig = d.parts, d.rig; opt = dict(tris=6500, size=2048, normal_size=1024, limit=(382000, 143000), flat=46.0, weight=D.detail, group=D.group, cards=d.cards(), calm=.10)
    else:
        import folk_people as P, folk_atlas as FA; say = lambda *a: print(*a, flush=True); C, spec = getattr(P, name.capitalize()), getattr(P, name.upper()); p = C(spec, fast=fast); parts, rig = p.parts, p.rig; extras = dict(grip=P.limb_frames(p.fig), lift=round(P.LIFT * p.k + p.fig.ank, 4)); up = np.array([0, 0, P.LIFT * p.k]); size = 1024 if fast else 2048
        say('clothes and hat made'); hat = p.hat_f; skins = p.a.skins(rig, spec['skin_tris'], hide=lambda q: hat(q) < -.0035, cut=spec['sleeve']) + p.locks(); tiles = P.skin_tiles(p.a, spec, size, say)
        for q in skins: q.V = q.V + up
        for q in parts:                                                                     # the figure stands on its soles
            if q.name not in ('stool', 'glass'): q.V = q.V + up
        for n in rig.names:
            if n not in ('stool', 'glass'): rig.at[n] = rig.at[n] + up
        extras['ground'] = round(float(min(q.V[:, 2].min() for q in parts)), 4)
        if os.environ.get('CLAY'): clay(p, parts, skins, tiles, os.environ['CLAY'])
        return FA.finish('folk_' + name, parts, skins, tiles, rig, out or os.path.join(OUT, f'folk_{name}.glb'), tris=dict(dayi=8166).get(name, 9900), size=size, limit=dict(teyze=(606000, 676000), dayi=(570000, 704000)).get(name, (1000000, 900000)), extras=extras, say=say, weight=(lambda *a: P.detail(*a) * P.below_arm(*a)) if name == 'dayi' else P.detail, calm=name == 'teyze')
    return FK.finish('folk_' + name, parts, rig, out or os.path.join(OUT, f'folk_{name}.glb'), extras=extras, say=lambda *a: print(*a, flush=True), **opt)


if __name__ == '__main__':
    import faulthandler, signal; faulthandler.register(signal.SIGUSR1)                     # kill -USR1 tells where it is
    base, nor = main(sys.argv[1], 'fast' in sys.argv)
    if os.environ.get('SHEET'): base.save(os.environ['SHEET'] + '_c.png'); nor.save(os.environ['SHEET'] + '_n.png')
