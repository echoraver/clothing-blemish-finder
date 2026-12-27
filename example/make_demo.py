"""Builds a tiny demo outfit from simple shapes, with blemishes planted on purpose, and exports it as three glbs.
  blender -b --factory-startup --python example/make_demo.py
Writes example/body.glb (the rig, a capsule body and a "bend" animation), example/shirt.glb and example/vest.glb.
Planted blemishes, all showing when the chest bends forward and the left arm lifts:
  - the vest is skinned to the hips only, so the shirt (skinned to the chest) pokes through it;
  - the buckle on the vest is skinned to the chest, so it comes away from the vest;
  - one point of the shirt is skinned to the left arm, so it turns into a spike;
  - a patch on the vest's left side has almost no texture space (smeared texture)."""
import math, os
import bpy, bmesh
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
bpy.ops.wm.read_factory_settings(use_empty=True)

# ---- rig
arm_data = bpy.data.armatures.new("Rig")
rig = bpy.data.objects.new("Rig", arm_data)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
B = {}
for name, h, t, par in [("hips", (0, 0, 0.90), (0, 0, 1.05), None), ("chest", (0, 0, 1.05), (0, 0, 1.40), "hips"),
                        ("head", (0, 0, 1.40), (0, 0, 1.70), "chest"),
                        ("arm_l", (0.17, 0, 1.36), (0.55, 0, 1.36), "chest"),
                        ("arm_r", (-0.17, 0, 1.36), (-0.55, 0, 1.36), "chest"),
                        ("leg_l", (0.08, 0, 0.90), (0.08, 0, 0.05), "hips"),
                        ("leg_r", (-0.08, 0, 0.90), (-0.08, 0, 0.05), "hips"),
                        ("toe_l", (0.08, 0, 0.05), (0.08, -0.15, 0.05), "leg_l"),      # toes point to the front (-Y)
                        ("toe_end_l", (0.08, -0.15, 0.05), (0.08, -0.2, 0.05), "toe_l")]:
    b = arm_data.edit_bones.new(name)
    b.head, b.tail = Vector(h), Vector(t)
    if par:
        b.parent = B[par]
    B[name] = b
bpy.ops.object.mode_set(mode='OBJECT')


def tube(bm, r, z0, z1, x=0.0, axis="z", seg=24, rings=10, caps=False):
    """A tube (open unless caps) along z, or along x for arms."""
    verts = []
    for i in range(rings + 1):
        s = z0 + (z1 - z0) * i / rings
        ring = []
        for k in range(seg):
            a = 2 * math.pi * k / seg
            p = (x + r * math.cos(a), r * math.sin(a), s) if axis == "z" else (s, r * math.sin(a), 1.36 + r * math.cos(a))
            ring.append(bm.verts.new(p))
        verts.append(ring)
    for i in range(rings):
        for k in range(seg):
            bm.faces.new((verts[i][k], verts[i][(k + 1) % seg], verts[i + 1][(k + 1) % seg], verts[i + 1][k]))
    if caps:
        bm.faces.new(list(reversed(verts[0])))
        bm.faces.new(verts[-1])


def cylinder_uvs(bm, smear_x=None):
    """Wrap-around UVs; faces with x above smear_x get almost no texture (a smeared patch, planted on purpose)."""
    uv = bm.loops.layers.uv.new("UVMap")
    for f in bm.faces:
        smear = smear_x is not None and f.calc_center_median().x > smear_x
        for lp in f.loops:
            p = lp.vert.co
            u, v = (math.atan2(p.y, p.x) / (2 * math.pi)) % 1.0, p.z
            lp[uv].uv = (0.3 + u * 0.002, 0.5 + v * 0.002) if smear else (u, v)


def mesh_obj(name, bm, weigh):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for bn in B:
        ob.vertex_groups.new(name=bn)
    for v in me.vertices:
        for bn, w in weigh(v.co).items():
            ob.vertex_groups[bn].add([v.index], w, 'REPLACE')
    ob.parent = rig
    ob.modifiers.new("Armature", 'ARMATURE').object = rig
    return ob


def body_weights(p):
    if abs(p.x) > 0.17 and p.z > 1.25:
        return {"arm_l" if p.x > 0 else "arm_r": 1.0}
    if p.z > 1.42:
        return {"head": 1.0}
    if p.z < 0.9:
        return {"leg_l" if p.x > 0 else "leg_r": 1.0}
    t = min(max((p.z - 0.98) / 0.14, 0), 1)
    return {"hips": 1 - t, "chest": t} if 0 < t < 1 else {"chest" if t >= 1 else "hips": 1.0}


bm = bmesh.new()
tube(bm, 0.15, 0.85, 1.42, caps=True)
tube(bm, 0.055, 0.17, 0.60, axis="x", caps=True)
tube(bm, 0.055, -0.60, -0.17, axis="x", caps=True)
tube(bm, 0.065, 0.08, 0.86, x=0.08, caps=True)
tube(bm, 0.065, 0.08, 0.86, x=-0.08, caps=True)
bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=12, radius=0.12, matrix=Matrix.Translation((0, 0, 1.55)))
body = mesh_obj("Body", bm, body_weights)

bm = bmesh.new()
tube(bm, 0.162, 0.95, 1.40, rings=14)
shirt = mesh_obj("Shirt", bm, body_weights)
spike = min(shirt.data.vertices, key=lambda v: v.co.y + abs(v.co.z - 1.2))   # one point weighted to the arm: a spike
for g in shirt.vertex_groups:
    g.remove([spike.index])
shirt.vertex_groups["arm_l"].add([spike.index], 1.0, 'REPLACE')

bm = bmesh.new()
tube(bm, 0.178, 1.08, 1.34, rings=8)
bmesh.ops.create_cube(bm, size=0.03, matrix=Matrix.Translation((0, -0.2, 1.29)))   # a buckle on the front (-Y)
cylinder_uvs(bm, smear_x=0.15)
vest = mesh_obj("Vest", bm, lambda p: {"chest": 1.0} if p.y < -0.18 and 1.265 < p.z < 1.315 else {"hips": 1.0})

# ---- a "bend" animation: chest forward, left arm up
act = bpy.data.actions.new("bend")
rig.animation_data_create().action = act
for f, bend, lift in ((1, 0, 0), (20, 0.35, 0.8), (40, 0.6, 1.4)):
    pb = rig.pose.bones["chest"]; pb.rotation_mode = 'XYZ'; pb.rotation_euler = (bend, 0, 0)
    pb.keyframe_insert("rotation_euler", frame=f)
    pb = rig.pose.bones["arm_l"]; pb.rotation_mode = 'XYZ'; pb.rotation_euler = (0, 0, lift)
    pb.keyframe_insert("rotation_euler", frame=f)
bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, 40
bpy.context.scene.frame_set(1)
for pb in rig.pose.bones:
    pb.matrix_basis = Matrix.Identity(4)


def export(ob, path, anim):
    bpy.ops.object.select_all(action='DESELECT')
    rig.select_set(True); ob.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_animations=anim)


export(body, os.path.join(HERE, "body.glb"), True)
export(shirt, os.path.join(HERE, "shirt.glb"), False)
export(vest, os.path.join(HERE, "vest.glb"), False)
print("DEMO written to", HERE)
