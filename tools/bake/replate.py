"""New tread plate for the steel ramps of a FINISHED harbour kit, without a new bake: the material tread() of kit_liman.py is painted into the places that the plates have in the kit's picture already, lit like in the bake
(sun with the shadows of the model, sky, the relief of the lenses). Everything else in the picture stays.
  python tools/bake/replate.py assets/models/kit_liman.glb [out=other.glb] [quality=86] [look=folder for pictures]"""
import io, math, os, sys
from types import SimpleNamespace
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_liman as K
from atlas import Texels
from bake import scene_of, surface
from lighter import metres, raw, read, write
from look import Look, tone
from trace import light

PLATES = {'kicker_steel': (K.kicker_steel, 'l_ktr2'), 'container_ramp': (K.container_ramp, 'crp_t')}


def main():
    o = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a); path = next(a for a in sys.argv[1:] if '=' not in a); J, D = read(path); look = Look('liman'); pics = {}
    for name, (make, mat) in PLATES.items():
        g = make().mesh(); at = [m.name for m in g.mats].index(mat); own = g.V[g.tri[g.mat == at]]; up = np.cross(own[:, 1] - own[:, 0], own[:, 2] - own[:, 0]); up /= np.linalg.norm(up, axis=1, keepdims=True); d = J['nodes'][next(i for i in J['scenes'][0]['nodes'] if J['nodes'][i]['name'] == name)]
        for p in J['meshes'][d['mesh']]['primitives']:
            V = metres(J, D, d, p); I = raw(J, D, p['indices']).reshape(-1, 3).astype(int); a = J['accessors'][p['attributes']['TEXCOORD_0']]; u = raw(J, D, p['attributes']['TEXCOORD_0']).astype(np.float64)
            if a.get('normalized'): u /= {5121: 255, 5123: 65535, 5120: 127, 5122: 32767}[a['componentType']]
            t = J['materials'][p['material']]['pbrMetallicRoughness']['baseColorTexture']; x = t.get('extensions', {}).get('KHR_texture_transform', {}); u = u * x.get('scale', (1, 1)) + x.get('offset', (0, 0)); q = J['textures'][t['index']]; k = q.get('source', q.get('extensions', {}).get('EXT_texture_webp', {}).get('source'))
            if k not in pics: v = J['bufferViews'][J['images'][k]['bufferView']]; b = v.get('byteOffset', 0); pics[k] = np.asarray(Image.open(io.BytesIO(bytes(D[b:b + v['byteLength']]))).convert('RGBA')).copy()
            im = pics[k]; H, W = im.shape[:2]; T = V[I]; c = T.mean(1); n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            pick = np.zeros(len(I), bool)          # faces that lie on the generator's plate and look the same way
            for w, e in zip(own, up): h = np.abs((c - w[0]) @ e) < .012; f = np.ones(len(c), bool); lo, hi = w.min(0) - .02, w.max(0) + .02; pick |= h & (n @ e > .97) & (c >= lo).all(1) & (c <= hi).all(1)
            if not pick.any(): continue
            T = T[pick]; uv = u[I[pick]]; m = SimpleNamespace(V=T.reshape(-1, 3), tri=np.arange(len(T) * 3).reshape(-1, 3), at=uv * (W, H), size=(W, H), cn=np.repeat(n[pick][:, None], 3, 1), fn=n[pick], uv=T[:, :, :2], rnd=np.zeros((len(T), 3)), mat=np.zeros(len(T), int), isl=np.zeros(len(T), int)); q = Texels(m, 2.2); px = float(np.median(q.px)); N = len(q.P)
            s = surface(q, [g.mats[at]], np.zeros(N, np.float32), np.zeros(N, np.float32), np.full(N, 99, np.float32)); sc = scene_of(g); sun, amb, *_ = light(sc, look, q.P + q.N * .006, q.N, q.NG, 10, 24, q.px, .45, 1)
            nn = q.bump(s['h'], 1.0); L = look.dir.astype(np.float32); cs = np.clip((nn * L).sum(1), 0, None); tilt = np.clip(1 + .45 * (nn[:, 2] - q.N[:, 2]), .5, 1.4); rgb = s['c'] * (look.sun / math.pi * (cs * sun)[:, None] + amb * tilt[:, None])
            gl = np.clip(1 - s['rough'], 0, 1); rgb += np.array((.80, .90, 1.0), np.float32) * (gl ** 2 * .22 * np.clip(cs * 1.4, 0, 1))[:, None]          # a wet, worn plate mirrors a little of the bright sky
            old = im.reshape(-1, 4)[q.ix][:, :3].mean(0); new = np.column_stack([tone(rgb, look.exposure), 1 - .5 * np.clip(s['paint'], 0, 1)]); im.reshape(-1, 4)[q.ix] = np.round(np.clip(new, 0, 1) * 255).astype(np.uint8); print(f'{name}: {int(pick.sum())} faces, {1 / px:.0f} points per metre, mean {old.round()} → {(new[:, :3].mean(0) * 255).round()}')
    B = bytearray(D)
    for k, im in pics.items():
        f = io.BytesIO(); Image.fromarray(im).save(f, 'WEBP', quality=int(o.get('quality', 86)), method=6); v = J['bufferViews'][J['images'][k]['bufferView']]; was = v['byteLength']; v['byteOffset'], v['byteLength'] = len(B), f.getbuffer().nbytes; B.extend(f.getvalue()); B.extend(b'\0' * (-len(B) % 4)); print(f'picture {k} {im.shape[1]} × {im.shape[0]}: {was} → {v["byteLength"]} bytes')
        if o.get('look'): Image.fromarray(im).convert('RGB').save(os.path.join(o['look'], f'replate_{k}.jpg'))
    write(J, bytes(B), {}, o.get('out', path))


if __name__ == '__main__': main()
