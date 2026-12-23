"""Optional review state for a sculpt copy. Keep the session in cage space."""
from contextlib import contextmanager
import math

import bpy
from mathutils import Vector


MASK = '制版审形 · 隐藏独立附片'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bounds(obj):
    ctx = bpy.context
    ctx.view_layer.update()
    ev = obj.evaluated_get(ctx.evaluated_depsgraph_get())
    # Subsurf may cache a conservative control-cage bound. Measure the actual
    # evaluated surface in world metres, including object transforms.
    zs = [(ev.matrix_world @ v.co).z for v in ev.data.vertices]
    require(zs, "求值网格为空")
    return min(zs), max(zs) - min(zs)


def detached_materials(obj, names):
    slots = {s.name: i for i, s in enumerate(obj.material_slots)}
    require(len(slots) == len(obj.material_slots) and set(names) <= slots.keys(), "材质槽缺失或重名")
    hide = {slots[n] for n in names}
    patch, keep = set(), set()
    for face in obj.data.polygons:
        (patch if face.material_index in hide else keep).update(face.vertices)
    require(patch and keep and not patch.intersection(keep), "仅可隐藏与主体完全分离的附片")
    return sorted(patch)


def check(obj, spec):
    require(isinstance(spec, dict) and set(spec) == {
        'root', 'scale', 'height_m', 'hide_objects', 'hide_materials'}, "请明确根控、倍率、米制身高和显示范围")
    for field in ('hide_objects', 'hide_materials'):
        val = spec[field]
        require(isinstance(val, list) and all(type(n) is str and n for n in val)
                and len(val) == len(set(val)), "显示范围应为不重复的名字列表")
    for field in ('scale', 'height_m'):
        val = spec[field]
        require(type(val) in (int, float) and math.isfinite(val) and val > 0, "倍率与身高应为正数")
    ctx = bpy.context
    units = ctx.scene.unit_settings
    require(units.system == 'METRIC' and units.scale_length == 1., "需要米制单位 1")
    rig = obj.find_armature()
    require(rig and rig.data.users == 1 and not rig.library and not rig.data.library
            and rig.data.pose_position == 'POSE', "需要本地单用户姿态骨架")
    root = rig.pose.bones.get(spec['root'])
    require(root and root.custom_shape and not root.parent and not root.bone.use_deform
            and not root.constraints and not any(root.lock_scale) and not any(root.lock_location)
            and tuple(root.scale) == (1., 1., 1.) and root.location.length == 0.,
            "需中性、可移动缩放、无约束的非形变根控")
    ad = rig.animation_data
    require(not ad or (not ad.action and not ad.nla_tracks and not any(
        d.data_path.startswith(root.path_from_id() + '.') for d in ad.drivers)),
        "根控受驱动或骨架含动作，停止另存")
    others = [ctx.view_layer.objects.get(n) for n in spec['hide_objects']]
    require(all(q and q != obj and q.type == 'MESH' and not q.library
                and q.visible_get() for q in others), "只能指定当前可见的其他本地网格")
    patch = []
    if spec['hide_materials']:
        require(MASK not in obj.modifiers and MASK not in obj.vertex_groups, "已有附片显示开关")
        patch = detached_materials(obj, spec['hide_materials'])
    return rig, root, others, patch


@contextmanager
def fitting_copy(obj, spec, space):
    """Stage only after the normal save guard passes. Unwind even on cold-open failure."""
    rig, root, others, patch = check(obj, spec)
    old = [(q, q.hide_viewport, q.hide_render) for q in others]
    original_location, original_scale = root.location.copy(), root.scale.copy()
    active = obj.vertex_groups.active_index
    overlay = space.overlay.show_overlays
    g = mod = None
    try:
        root.scale = (spec['scale'],) * 3
        floor, height = bounds(obj)
        require(abs(height - spec['height_m']) <= .0001, "实际身高与清单相差超过 0.1 mm")
        mat = root.matrix.copy()
        mat.translation += rig.matrix_world.to_3x3().inverted() @ Vector((0, 0, -floor))
        root.location = rig.convert_space(pose_bone=root, matrix=mat,
                                          from_space='POSE', to_space='LOCAL').translation
        for q in others:
            q.hide_render = q.hide_viewport = True
        if patch:
            g = obj.vertex_groups.new(name=MASK)
            g.add(patch, 1., 'REPLACE')
            mod = obj.modifiers.new(MASK, 'MASK')
            mod.vertex_group = g.name
            mod.invert_vertex_group = True
            mod.threshold = .5
            obj.vertex_groups.active_index = active
        space.overlay.show_overlays = False
        floor, height = bounds(obj)
        require(abs(floor) < .0001 and abs(height - spec['height_m']) <= .0001,
                "显示范围或根控改变了落地位置或实际身高")
        yield dict(**spec, floor_m=floor, measured_m=height, location=list(root.location))
    finally:
        space.overlay.show_overlays = overlay
        if mod is not None:
            obj.modifiers.remove(mod)
        if g is not None:
            obj.vertex_groups.remove(g)
            obj.vertex_groups.active_index = active
        for q, viewport, render in old:
            q.hide_viewport, q.hide_render = viewport, render
        root.location, root.scale = original_location, original_scale
        bpy.context.view_layer.update()

