"""Folk, all together: bakes the people and the dog who run after the rider → assets/models/folk_*.glb (read by src/render/folk.js).

  nice env NUMBA_NUM_THREADS=2 python tools/bake/folk.py dayi|teyze|kopek [fast]        (numpy, numba, embreex, scikit-image, bpy; 2-4 minutes each)

folk_kit.py: bones, light mesh, pictures, file · folk_people.py: Dayı, Teyze, slipper, stool, tea · folk_dog.py: the dog. `fast`: coarse cloth, to look at.
The slipper of the shots is not a file of its own: folk.js cuts it out of Dayı's mesh (everything that hangs on the bone slipR)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'blender')); OUT = os.path.join(HERE, '..', '..', 'assets', 'models')


def main(name, fast=False):
    import folk_kit as FK
    if name == 'kopek':
        import folk_dog as D; d = D.Dog(); extras = d.extras(); parts, rig = d.parts, d.rig; opt = dict(tris=6200, size=1024, normal_size=512, limit=(170000, 70000), weight=D.detail, group=D.group)
    else:
        import folk_people as P; C, spec = getattr(P, name.capitalize()), getattr(P, name.upper()); p = C(spec, fast=fast); parts, rig = p.parts, p.rig; extras = dict(grip=P.limb_frames(p.fig), lift=round(P.LIFT * p.k + p.fig.ank, 4)); up = np.array([0, 0, P.LIFT * p.k])
        for q in parts:                                                                     # the figure stands on its soles
            if q.name not in ('stool', 'glass'): q.V = q.V + up
        for n in rig.names:
            if n not in ('stool', 'glass'): rig.at[n] = rig.at[n] + up
        extras['ground'] = round(float(min(q.V[:, 2].min() for q in parts)), 4); far = name == 'teyze'; opt = dict(tris=8600, size=1024, normal_size=512 if far else None, limit=(205000, 60000 if far else 150000), weight=P.detail)     # Teyze is never close
    return FK.finish('folk_' + name, parts, rig, os.path.join(OUT, f'folk_{name}.glb'), extras=extras, say=lambda *a: print(*a, flush=True), **opt)


if __name__ == '__main__':
    import faulthandler, signal; faulthandler.register(signal.SIGUSR1)                     # kill -USR1 tells where it is
    base, nor = main(sys.argv[1], 'fast' in sys.argv)
    if os.environ.get('SHEET'): base.save(os.environ['SHEET'] + '_c.png'); nor.save(os.environ['SHEET'] + '_n.png')
