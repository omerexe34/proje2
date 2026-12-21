"""rider_b: turns numpy meshes into the contract's rider GLB (armature, empties, skin weights, custom normals, vertex colours, textures)."""
import math, os
from bkit import *
from rider_b_rig import BONES, PARENT, CHILD, Skeleton


def build_armature(sk: Skeleton, name='Rider'):
    arm = bpy.data.objects.new(name, bpy.data.armatures.new(name)); bpy.context.collection.objects.link(arm)
    select(arm); bpy.ops.object.mode_set(mode='EDIT')
    for n in BONES:
        b = arm.data.edit_bones.new(n); b.head = sk.J[n]; b.tail = sk.tail(n)
    for n, p in PARENT.items(): arm.data.edit_bones[n].parent = arm.data.edit_bones[p]
    bpy.ops.object.mode_set(mode='OBJECT')
    for n, (bone, pos, A) in sk.anchors.items():
        e = empty(n); e.parent = arm; e.parent_type = 'BONE'; e.parent_bone = bone
        X, Up, Right = (Vector(A[:, i]) for i in range(3))
        M = Matrix((X, -Right, Up)).transposed().to_4x4(); M.translation = Vector(pos)      # Blender axes of the empty: x = X, y = -Z_game, z = Y_game
        bpy.context.view_layer.update(); e.matrix_world = M
    return arm


def skinned(name, V, F, W, arm, material, UV=None, N=None, col=None, morphs=None):
    """V (n,3), F list/array of faces, W (n, bones), UV per corner (sum(len(f)), 2), N custom vertex normals, col (n,4) vertex colours,
    morphs {name: (n,3) positions}. Materials: one, or (list, per-face index)."""
    F = [tuple(map(int, f)) for f in F]
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in V], [], F)
    if UV is not None:
        lay = me.uv_layers.new(name='UVMap'); lay.data.foreach_set('uv', np.asarray(UV, np.float32).ravel())
    mats, idx = material if isinstance(material, tuple) else ([material], None)
    for m in mats: me.materials.append(m)
    if idx is not None: me.polygons.foreach_set('material_index', np.asarray(idx, np.int32))
    me.polygons.foreach_set('use_smooth', [True] * len(F))
    me.update()
    if col is not None:
        a = me.color_attributes.new(name='Color', type='FLOAT_COLOR', domain='POINT'); a.data.foreach_set('color', np.asarray(col, np.float32).ravel()); me.color_attributes.active_color = a
    if N is not None: me.normals_split_custom_set_from_vertices([tuple(map(float, v)) for v in N])
    o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o)
    for i, b in enumerate(BONES):
        w = W[:, i]; nz = np.nonzero(w > 0)[0]
        if not len(nz): continue
        g = o.vertex_groups.new(name=b)
        for v in nz: g.add([int(v)], float(w[v]), 'REPLACE')
    if morphs:
        o.shape_key_add(name='Basis')
        for k, P in morphs.items():
            sk_ = o.shape_key_add(name=k); sk_.data.foreach_set('co', np.asarray(P, np.float32).ravel()); sk_.value = 0
    o.parent = arm; o.modifiers.new('arm', 'ARMATURE').object = arm
    return o


def tex_material(name, base=None, normal=None, orm=None, rough=0.8, metal=0.0, color=(0.8, 0.8, 0.8), vcol=False):
    """Principled material with mask / normal / ORM images (paths to PNG files)."""
    m = mat(name, color, rough, metal); nt = m.node_tree; b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    def img(p, cs):
        n = nt.nodes.new('ShaderNodeTexImage'); n.image = bpy.data.images.load(p, check_existing=True); n.image.colorspace_settings.name = cs; return n
    if base: nt.links.new(img(base, 'sRGB').outputs['Color'], b.inputs['Base Color'])
    if normal:
        nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(img(normal, 'Non-Color').outputs['Color'], nm.inputs['Color']); nt.links.new(nm.outputs['Normal'], b.inputs['Normal'])
    if orm:
        t = img(orm, 'Non-Color'); sep = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(t.outputs['Color'], sep.inputs['Color'])
        nt.links.new(sep.outputs['Green'], b.inputs['Roughness']); nt.links.new(sep.outputs['Blue'], b.inputs['Metallic'])
        g = bpy.data.node_groups.get('glTF Material Output') or bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
        if 'Occlusion' not in [i.name for i in g.interface.items_tree]: g.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
        gn = nt.nodes.new('ShaderNodeGroup'); gn.node_tree = g; nt.links.new(sep.outputs['Red'], gn.inputs['Occlusion'])
    return m
