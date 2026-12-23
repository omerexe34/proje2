"""Quick good pictures at home. Always through the queue: bash tmp/ekip/slot.sh $BAKE_PY your_script.py

    import preview
    preview.sheet([[cell, cell, …], …], 'out.jpg', size=(360, 460))         # own ray tracer (embree): sun, sky, soft shadows, skin that lets red light through; a sheet of 15 heads in 10 to 20 s
    preview.cycles([[cell, …], …], 'out.jpg')                               # the same with Blender as a module (bpy): finer, but minutes
cell = dict(things=[…], yaw=35, pitch=0, at=(x, y, z), span=.32)
A thing = dict(mesh=Mesh, color=, rough=, height=, kind='skin' | 'eye' | 'hair' | 'plain', bump= mm). color: '#rrggbb', (r, g, b) or a picture (S, S, 3) sRGB 0 … 1 for the UV map of the mesh, with a fourth channel cut out by it (lashes, hair cards); height: picture in mm.
yaw 0 = from the front, 90 = the person's left side, 180 = from behind. at = middle of the picture in the person's axes (metres), span = height of the picture in metres."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human as H


def _image(bpy, a, name, data=False):
    a = np.asarray(a, np.float32); a = a[..., None].repeat(3, 2) if a.ndim == 2 else a; h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, float_buffer=data); im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'
    b = np.ones((h, w, 4), np.float32); b[..., :3] = a[::-1]; im.pixels.foreach_set(b.ravel()); im.update(); return im


def _lin(c):
    if isinstance(c, str): c = [int(c.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = np.asarray(c, float); return np.where(c < .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


_mats = {}


def _material(bpy, t):
    key = (id(t.get('color')) if not isinstance(t.get('color'), (str, tuple)) else t['color'], id(t.get('rough')) if isinstance(t.get('rough'), np.ndarray) else t.get('rough'), id(t.get('height')), t.get('kind'))
    if key in _mats: return _mats[key]
    m = bpy.data.materials.new('m'); m.use_nodes = True; N, L = m.node_tree.nodes, m.node_tree.links; b = N['Principled BSDF']; c, kind = t.get('color', '#c79a7c'), t.get('kind', 'skin')
    if isinstance(c, np.ndarray) and c.ndim == 3: q = N.new('ShaderNodeTexImage'); q.image = _image(bpy, c, 'c'); q.extension = 'EXTEND'; L.new(q.outputs['Color'], b.inputs['Base Color'])
    else: b.inputs['Base Color'].default_value = (*_lin(c), 1)
    r = t.get('rough', .45)
    if isinstance(r, np.ndarray): q = N.new('ShaderNodeTexImage'); q.image = _image(bpy, r, 'r', True); q.extension = 'EXTEND'; L.new(q.outputs['Color'], b.inputs['Roughness'])
    else: b.inputs['Roughness'].default_value = r
    if t.get('height') is not None: q = N.new('ShaderNodeTexImage'); q.image = _image(bpy, t['height'], 'h', True); q.extension = 'EXTEND'; u = N.new('ShaderNodeBump'); u.inputs['Distance'].default_value = .001 * t.get('bump', 1.); u.inputs['Strength'].default_value = 1.; L.new(q.outputs['Color'], u.inputs['Height']); L.new(u.outputs['Normal'], b.inputs['Normal'])
    if kind == 'skin': b.inputs['Subsurface Weight'].default_value = t.get('sss', .35); b.inputs['Subsurface Radius'].default_value = (1, .35, .18); b.inputs['Subsurface Scale'].default_value = .0025; b.inputs['Specular IOR Level'].default_value = .4
    if kind == 'eye': b.inputs['Coat Weight'].default_value = 1; b.inputs['Coat Roughness'].default_value = .02
    if kind == 'hair': b.inputs['Specular IOR Level'].default_value = .35
    _mats[key] = m; return m


def cycles(rows, out, size=(360, 460), samples=48, light=1., back='#5d6468', flat=False):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); _mats.clear(); sc = bpy.context.scene; W, Hh = size; cols = max(len(r) for r in rows); unit = 1.; asp = W / Hh
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row):
            if not cell: continue
            k = unit / cell.get('span', .32); R = H.rot((1, 0, 0), cell.get('pitch', 0)) @ H.rot((0, 1, 0), -cell.get('yaw', 0)); at = np.asarray(cell.get('at', (0, 0, 0)), float); off = np.array([(ci - (cols - 1) / 2) * asp * unit, -(ri - (len(rows) - 1) / 2) * unit, 0])
            for t in cell['things']:
                m = t['mesh']; v = ((m.v - at) @ R.T) * k + off; v = v[:, [0, 2, 1]] * (1, -1, 1)              # screen x, away from the camera, up
                me = bpy.data.meshes.new('o'); f = m.f; me.from_pydata(v.tolist(), [], f.tolist()); uv = me.uv_layers.new(name='uv'); uv.data.foreach_set('uv', m.uv[m.fuv.ravel()].astype(np.float32).ravel()); me.polygons.foreach_set('use_smooth', np.full(len(f), not flat)); mat = _material(bpy, t)
                me.materials.append(mat); me.update(); o = bpy.data.objects.new('o', me); sc.collection.objects.link(o)
                if t.get('kind', 'skin') == 'skin' and 'sss' not in t: mat.node_tree.nodes['Principled BSDF'].inputs['Subsurface Scale'].default_value = .0025 * k
                for q in mat.node_tree.nodes:
                    if q.type == 'BUMP': q.inputs['Distance'].default_value = .001 * k * t.get('bump', 1.)
    w = bpy.data.worlds.new('w'); w.use_nodes = True; sc.world = w; w.node_tree.nodes['Background'].inputs[0].default_value = (.62, .72, .85, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .55 * light
    def sun(d, e, c, a): l = bpy.data.lights.new('s', 'SUN'); l.energy = e * light; l.color = c; l.angle = math.radians(a); o = bpy.data.objects.new('s', l); from mathutils import Vector; o.rotation_euler = Vector(d).to_track_quat('-Z', 'Y').to_euler(); sc.collection.objects.link(o)
    sun((.55, .75, -.62), 2.6, (1, .95, .88), 9); sun((-.8, .35, -.2), .7, (.8, .9, 1), 30); sun((-.3, -.9, -.45), 1.1, (1, .97, .93), 12)
    p = bpy.data.meshes.new('p'); s = 40; p.from_pydata([(-s, 9, -s), (s, 9, -s), (s, 9, s), (-s, 9, s)], [], [(0, 1, 2, 3)]); bm = bpy.data.materials.new('b'); bm.use_nodes = True; bb = bm.node_tree.nodes['Principled BSDF']; bb.inputs['Emission Color'].default_value = (*_lin(back), 1); bb.inputs['Emission Strength'].default_value = 1; bb.inputs['Base Color'].default_value = (0, 0, 0, 1); p.materials.append(bm); sc.collection.objects.link(bpy.data.objects.new('p', p))
    cam = bpy.data.cameras.new('c'); cam.type = 'ORTHO'; fullw, fullh = cols * asp * unit, len(rows) * unit; cam.ortho_scale = max(fullw, fullh); co = bpy.data.objects.new('c', cam); co.location = (0, -6, 0); co.rotation_euler = (math.pi / 2, 0, 0); sc.collection.objects.link(co); sc.camera = co
    r = sc.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y = cols * W, len(rows) * Hh; r.resolution_percentage = 100; c = sc.cycles; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.use_denoising = True; c.max_bounces = 5; c.device = 'CPU'; r.threads_mode = 'FIXED'; r.threads = int(os.environ.get('OMP_NUM_THREADS', 2)); r.use_persistent_data = False
    sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; sc.view_settings.exposure = .35
    r.image_settings.file_format = 'JPEG' if out.endswith('jpg') else 'PNG'
    if out.endswith('jpg'): r.image_settings.quality = 92
    r.filepath = os.path.abspath(out); bpy.ops.render.render(write_still=True); print('wrote', out)


# ==================================================================================================== own tracer
def _sample(im, uv):
    """Bilinear, uv with v upwards."""
    h, w = im.shape[:2]; x = np.clip(uv[:, 0] * w - .5, 0, w - 1.001); y = np.clip((1 - uv[:, 1]) * h - .5, 0, h - 1.001); i, j = x.astype(int), y.astype(int); a, b = (x - i).astype(np.float32), (y - j).astype(np.float32); i1, j1 = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    if im.ndim == 3: a, b = a[:, None], b[:, None]
    return (im[j, i] * (1 - a) + im[j, i1] * a) * (1 - b) + (im[j1, i] * (1 - a) + im[j1, i1] * a) * b


def _tone(c):
    """A colour in full light comes out as it was painted; only very bright places are pressed together."""
    c = np.maximum(c, 0) * .54; c = np.where(c < .6, c, .6 + .4 * (1 - np.exp(-(c - .6) / .4))); return np.where(c < .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-6) ** (1 / 2.4) - .055)


SUN, SUNC, SKYC, GROUND = H.nrm(np.array([-.40, .55, .73])), np.array([1.30, 1.22, 1.10]) * 1.15, np.array([.72, .77, .88]), np.array([.40, .37, .33])


def sheet(rows, out, size=(360, 460), samples=6, light=1., back='#566065', ss=2, sun=SUN, sss=1.):
    from embreex import rtcore_scene
    from embreex.mesh_construction import TriangleMesh
    from scipy.ndimage import gaussian_filter
    from PIL import Image
    W, Hh = size[0] * ss, size[1] * ss; cols = max(len(r) for r in rows); page = np.zeros((len(rows) * size[1], cols * size[0], 3), np.float32) + np.asarray(_lin(back) if isinstance(back, str) else back, np.float32) / .54; rng = np.random.default_rng(1); sun = H.nrm(np.asarray(sun, float))
    for ri, row in enumerate(rows):
        for ci, cell in enumerate(row):
            if not cell: continue
            R = H.rot((1, 0, 0), cell.get('pitch', 0)) @ H.rot((0, 1, 0), -cell.get('yaw', 0)); at = np.asarray(cell.get('at', (0, 0, 0)), float); span = cell.get('span', .32); VV, NN, UV, tid = [], [], [], []; seen = [isinstance(t.get('color'), np.ndarray) and t['color'].ndim == 3 and t['color'].shape[2] == 4 for t in cell['things']]          # pictures with a fourth channel are cut out by it: lashes, hair
            for k, t in enumerate(cell['things']):
                m = t['mesh']; F, T, _ = m.tri(); v = (m.v - at) @ R.T; n = m.normals() @ R.T; VV.append(v[F]); NN.append(n[F]); UV.append(m.uv[T]); tid.append(np.full(len(F), k))
            VV, NN, UV, tid = (np.concatenate(q) for q in (VV, NN, UV, tid)); thin = np.array(seen)[tid]; solid, web = np.nonzero(~thin)[0], np.nonzero(thin)[0]; sc = rtcore_scene.EmbreeScene(); msh = TriangleMesh(sc, VV.astype(np.float32)); so = rtcore_scene.EmbreeScene(); mso = TriangleMesh(so, VV[solid].astype(np.float32)); we = rtcore_scene.EmbreeScene(); mwe = TriangleMesh(we, VV[web].astype(np.float32)) if len(web) else None
            def alpha(tr, u, v):
                b = np.stack([1 - u - v, u, v], 1)[..., None]; w = (UV[tr] * b).sum(1); a = np.ones(len(tr), np.float32)
                for k in np.nonzero(seen)[0]: i = tid[tr] == k; a[i] = _sample(cell['things'][k]['color'][..., 3].astype(np.float32), w[i])
                return a
            px = span / Hh; x = (np.arange(W) + .5 - W / 2) * px; y = (Hh / 2 - np.arange(Hh) - .5) * px; X, Y = np.meshgrid(x, y); o = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 3.)], 1).astype(np.float32); d = np.tile(np.array([0, 0, -1], np.float32), (len(o), 1)); r = sc.run(o, d, output=1); pid, pu, pv, tf = r['primID'].copy(), r['u'].copy(), r['v'].copy(), r['tfar'].copy(); go = np.arange(len(o))
            for _ in range(24 if len(web) else 0):                              # through the gaps of lashes and hair
                go = go[pid[go] >= 0]; go = go[thin[pid[go]]]
                if not len(go): break
                go = go[rng.random(len(go)) > alpha(pid[go], pu[go], pv[go])]; o[go, 2] -= tf[go] + 2e-5
                if not len(go): break
                r = sc.run(o[go], d[go], output=1); pid[go], pu[go], pv[go], tf[go] = r['primID'], r['u'], r['v'], r['tfar']
            hit = pid >= 0; tr = pid[hit]; bu, bv = pu[hit], pv[hit]; b = np.stack([1 - bu - bv, bu, bv], 1)[..., None]
            p = (VV[tr] * b).sum(1); n = H.nrm((NN[tr] * b).sum(1)); g = H.nrm(np.cross(VV[tr, 1] - VV[tr, 0], VV[tr, 2] - VV[tr, 0])); g *= np.where((g[:, 2:] < 0), -1, 1); back_ = n[:, 2] < -.2; n[back_] *= -1; uv = (UV[tr] * b).sum(1); th = tid[tr]; n0 = n
            alb = np.zeros((len(tr), 3), np.float32); ro = np.zeros(len(tr), np.float32); sk = np.zeros(len(tr), bool); wet = np.zeros(len(tr), bool)
            for k, t in enumerate(cell['things']):
                i = th == k
                if not i.any(): continue
                c = t.get('color', '#c79a7c'); alb[i] = _lin(_sample(c[..., :3].astype(np.float32), uv[i])) if isinstance(c, np.ndarray) and c.ndim == 3 else _lin(c); q = t.get('rough', .45); ro[i] = _sample(q.astype(np.float32), uv[i]) if isinstance(q, np.ndarray) else q; sk[i] = t.get('kind', 'skin') == 'skin'; wet[i] = t.get('kind') == 'eye'
                if t.get('height') is not None:                                  # relief: slope of the height along the surface
                    hm = t['height'].astype(np.float32) * .001 * t.get('bump', 1.); S = hm.shape[0]; e1, e2 = VV[tr[i], 1] - VV[tr[i], 0], VV[tr[i], 2] - VV[tr[i], 0]; u1, u2 = UV[tr[i], 1] - UV[tr[i], 0], UV[tr[i], 2] - UV[tr[i], 0]; det = u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]; det = np.where(np.abs(det) < 1e-14, 1e-14, det)[:, None]; du = (e1 * u2[:, 1:] - e2 * u1[:, 1:]) / det; dv = (e2 * u1[:, :1] - e1 * u2[:, :1]) / det; q = max(1., .5 * px / (np.median(np.linalg.norm(du, axis=1)) / S)); w = q / S; hu = (_sample(hm, uv[i] + (w, 0)) - _sample(hm, uv[i] - (w, 0))) / (2 * w); hv = (_sample(hm, uv[i] + (0, w)) - _sample(hm, uv[i] - (0, w))) / (2 * w); nn = n0[i]; A, B_ = np.cross(dv, nn), np.cross(nn, du); D = (du * A).sum(1, keepdims=True); D = np.where(np.abs(D) < 1e-12, 1e-12, D); gr = (hu[:, None] * A + hv[:, None] * B_) / D; n[i] = H.nrm(nn - np.clip(gr, -1.2, 1.2))
            lift = np.minimum(((p[:, None] - VV[tr]) * NN[tr]).sum(2), 0) * b[..., 0]; lift = -(NN[tr] * lift[..., None]).sum(1); lift[back_] = 0; lift *= np.minimum(1, 3e-4 / np.maximum(np.linalg.norm(lift, axis=1), 1e-9))[:, None]; lift += g * np.maximum(0, -(lift * g).sum(1))[:, None]; org = (p + lift + g * 1.5e-4).astype(np.float32)                     # from the round surface instead of the flat triangle: no edges in the shadow
            dim = np.array([t.get('kind') == 'plain' for t in cell['things']])[th]                                     # white teeth are lit by the lips and by each other
            def free(dr):
                dr = dr.astype(np.float32); f = so.run(org, dr, output=1)['primID'] < 0
                if len(web): i = np.nonzero(f)[0]; q = we.run(org[i], dr[i], output=1); k = q['primID'] >= 0; f[i[k]] = rng.random(k.sum()) > .8 * alpha(web[q['primID'][k]], q['u'][k], q['v'][k])
                return f
            irr = np.zeros((len(p), 3)); sd = np.zeros(len(p)); f = H.nrm(np.where(np.abs(n0[:, :1]) < .7, np.cross(n0, (1., 0, 0)), np.cross(n0, (0, 1., 0)))); f2 = np.cross(n0, f)
            for s_ in range(samples):
                a, z = rng.random(len(p)) * 2 * np.pi, (s_ + rng.random(len(p))) / samples; rr = np.sqrt(z); dr = f * (rr * np.cos(a))[:, None] + f2 * (rr * np.sin(a))[:, None] + n0 * np.sqrt(1 - z)[:, None]; op = free(dr); up = dr[:, 1:2] * .5 + .5; irr += np.where(op[:, None], SKYC * up + GROUND * (1 - up), np.where(dim[:, None], np.array([.55, .42, .36]), np.array([.20, .10, .07])) * (.4 + .6 * up)) / samples
            for s_ in range(samples): dr = H.nrm(sun + rng.normal(0, .10, (len(p), 3))); sd += free(dr) / samples
            sd[dim] = np.maximum(sd[dim], .35)                                                  # light goes on inside a tooth
            nl = n @ sun; wr = np.where(sk[:, None], np.array([.22, .08, .04]) * sss, 0); lam = np.clip((nl[:, None] + wr) / (1 + wr) ** 2, 0, None); fill = np.clip(n @ H.nrm(np.array([.8, .25, .5])), 0, 1)[:, None] * np.array([.16, .19, .24]); L = irr + fill + lam * SUNC * sd[:, None]
            buf = np.zeros((Hh * W, 3), np.float32); msk = np.zeros(Hh * W, np.float32); idx = np.nonzero(hit)[0]; full = np.zeros((Hh * W, 3), np.float32)
            if sss and sk.any():                                                 # red light wanders about 1.5 mm in skin, green .6, blue .3
                buf[idx[sk]] = L[sk]; msk[idx[sk]] = 1; bi, mi = buf.reshape(Hh, W, 3), msk.reshape(Hh, W); soft = np.stack([gaussian_filter(bi[..., c], q / px * sss) / np.maximum(gaussian_filter(mi, q / px * sss), 1e-3) for c, q in enumerate((.0014, .0006, .0003))], 2).reshape(-1, 3); L[sk] = L[sk] * .35 + soft[idx[sk]] * .65
            vw = np.array([0, 0, 1.]); hv_ = H.nrm(sun + vw); nh = np.clip((n * hv_).sum(1), 0, 1); nv = np.clip(n[:, 2], .02, 1); a2 = np.maximum(ro, .05) ** 4; D_ = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2); kk = np.maximum(ro, .05) ** 2 / 2; G = 1 / ((nv * (1 - kk) + kk) * (np.clip(nl, 0, 1) * (1 - kk) + kk)) / 4; F0 = .028 + .972 * (1 - np.clip(hv_ @ vw, 0, 1)) ** 5; spec = np.minimum(D_ * G * F0 * np.clip(nl, 0, 1), 6) * sd
            rf = 2 * nv[:, None] * n - vw; ref = sum(free(H.nrm(rf + rng.normal(0, .5, rf.shape) * np.where(wet, 0, ro)[:, None])) for _ in range(3)) / 3.; fr = .028 + np.where(wet, .97, .30) * (1 - nv) ** 5 * (1 - ro) ** 2; up = np.clip(rf[:, 1:2] * .5 + .5, 0, 1); win = np.exp(-((rf - H.nrm(np.array([.5, .55, .67]))) ** 2).sum(1) / .03)[:, None] * 5 * wet[:, None]; env = (SKYC * up + GROUND * (1 - up)) * 1.2 + win; col = alb * L + (spec[:, None] * SUNC * 1.5) + env * (fr * (ref * .85 + .15) * np.where(wet, 1, .7))[:, None]
            full[:] = (_lin(back) if isinstance(back, str) else np.asarray(back)) / .54; full[idx] = col * light; im = full.reshape(Hh, W, 3).reshape(size[1], ss, size[0], ss, 3).mean((1, 3)); page[ri * size[1]:(ri + 1) * size[1], ci * size[0]:(ci + 1) * size[0]] = im
    Image.fromarray((_tone(page) * 255 + .5).astype(np.uint8)).save(out, quality=93); print('wrote', out, flush=True)
