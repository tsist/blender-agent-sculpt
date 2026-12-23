"""Viewport-first editing. All data changes go through workbench.run."""
import textwrap

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy.types import Operator, Panel, PropertyGroup
from bpy_extras import view3d_utils
from mathutils.bvhtree import BVHTree
from mathutils import Matrix, Vector
from mathutils.geometry import barycentric_transform

from . import influence


def _run(obj, action, params=None):
    from .workbench import run
    return run(obj, action, params or {})


def _redraw(context):
    if context.screen:
        for area in context.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _armature_cage(context, obj):
    """Evaluate skinning on a temporary object sharing the untouched input mesh.

    Keep exactly the original point order. The original object's visibility,
    modifier flags, active key and selection must never be changed for a pick.
    """
    visible = [m for m in obj.modifiers if m.show_viewport]
    if any(m.type == 'MASK' and m.mode != 'VERTEX_GROUP' for m in visible):
        raise ValueError("拾取仅支持顶点组蒙版，请先检查骨架蒙版")
    stack = [m for m in visible if m.type != 'MASK']
    skins = [m for m in stack if m.type == 'ARMATURE' and m.object]
    if not skins:
        return None
    if len(skins) > 1:
        raise ValueError("多重骨架请先在中性工作副本取面")
    skin = skins[0]
    if stack[0] != skin:
        raise ValueError("骨架前存在其他修改器，无法保证拾取和原笼一致")
    if skin.object.data.pose_position != 'POSE':
        return None
    # Fast path: when every evaluated deform bone has an identity skinning channel
    # (and no segmented B-bone bend), the posed cage equals the pre-armature mixed cage.
    ev_rig = skin.object.evaluated_get(context.evaluated_depsgraph_get())
    if ev_rig and ev_rig.pose and ev_rig.pose.bones:
        ident = Matrix.Identity(4)
        is_neutral = True
        for pb in ev_rig.pose.bones:
            if not pb.bone.use_deform:
                continue
            if pb.bone.bbone_segments > 1:
                is_neutral = False
                break
            ch = pb.matrix_channel
            if any(abs(ch[r][c] - ident[r][c]) > 1e-6 for r in range(4) for c in range(4)):
                is_neutral = False
                break
        if is_neutral:
            return None
    # IK / constraints can move the skin even with identity pose bases.
    from .workbench import _coords
    # Copying the entire object and stripping a Nodes modifier can leak ID
    # users for its object sockets. Bind only the original mesh and skin.
    probe = bpy.data.objects.new("AS · 拾取控制笼", obj.data)
    try:
        probe.matrix_world = obj.matrix_world
        if probe.vertex_groups.keys() != obj.vertex_groups.keys():
            raise ValueError("无法核对骨架控制笼的顶点组")
        bind = probe.modifiers.new(skin.name, 'ARMATURE')
        for prop in ('object', 'vertex_group', 'invert_vertex_group',
                     'use_vertex_groups', 'use_bone_envelopes',
                     'use_deform_preserve_volume', 'use_multi_modifier'):
            setattr(bind, prop, getattr(skin, prop))
        probe.hide_render = True
        context.scene.collection.objects.link(probe)
        context.view_layer.update()
        ev = probe.evaluated_get(context.evaluated_depsgraph_get())
        if (ev == probe or len(ev.data.vertices) != len(obj.data.vertices)
                or not np.array_equal(influence._read(ev.data.loops, 'vertex_index'),
                                      influence._read(obj.data.loops, 'vertex_index'))):
            raise ValueError("无法验证骨架控制笼，已停止拾取")
        return _coords(ev.data.vertices)
    finally:
        bpy.data.objects.remove(probe, do_unlink=True)
        context.view_layer.update()


def _triangle_frame(triangle):
    """Two edge vectors and a normal scaled by the square root of area."""
    a, b, c = map(Vector, triangle)
    u, v = b-a, c-a
    n = u.cross(v)
    if n.length <= 1e-6 * u.length * v.length:
        raise ValueError("起笔三角形退化，请换一个位置")
    return Matrix((u, v, n / n.length**.5)).transposed()


def _pick(context, obj, region, xy, *, drag=False):
    """Resolve a pixel against the mixed shape keys in original cage order.

    A scene ray is an occlusion test only. No evaluated polygon index is ever
    used to address the original mesh. A masked hit cannot pick through to a
    deeper sheet. Hidden faces can be passed through deliberately.
    """
    from .workbench import pick_cage
    mixed = pick_cage(obj, reselect=not drag)
    if not obj.visible_get(viewport=context.space_data) or obj.hide_select:
        raise ValueError("当前网格不可见或禁止选取")
    rv = context.region_data
    if rv is None or region.type != 'WINDOW':
        raise ValueError("请在三维视口内取面")
    origin = view3d_utils.region_2d_to_origin_3d(region, rv, xy)
    direction = view3d_utils.region_2d_to_vector_3d(region, rv, xy)
    graph = context.evaluated_depsgraph_get()
    hit, _, _, _, other, _ = context.scene.ray_cast(graph, origin, direction)
    if (hit and other and other.original != obj.original and not obj.show_in_front
            and other.original.visible_get(viewport=context.space_data)):
        raise ValueError("前方有其他物体遮挡，请先隔离要编辑的网格")
    mesh = obj.data
    posed = _armature_cage(context, obj)
    points = mixed if posed is None else posed
    # Reuse the selector's visibility rules, including enabled Mask modifiers.
    # Keep masked (but visible) faces in the tree so clicks cannot tunnel.
    surface = influence._Surface(obj, True)
    starts = influence._read(mesh.polygons, 'loop_start')
    blocked = np.logical_and.reduceat(surface.hidden[surface.loops], starts)
    ids = np.flatnonzero(~(surface.hidden_faces | blocked))
    if not ids.size:
        raise ValueError("原网格没有可见面，请先恢复显示")
    matrix = obj.matrix_world.inverted()
    # Never use polygon indices from a subdivided output. A visible quad may
    # be non-planar or partially protected, so test the triangle actually hit.
    tri = mesh.loop_triangles
    source = influence._read(tri, 'polygon_index')
    keep = ~(surface.hidden_faces | blocked)[source]
    triplets = influence._read(tri, 'vertices', width=3)[keep]
    owners = source[keep]
    tree = BVHTree.FromPolygons(points.tolist(), triplets.tolist(), all_triangles=True)
    local_dir = (matrix.to_3x3() @ direction).normalized()
    if not rv.is_perspective:
        # Orthographic far clips can dwarf small parts and lose click precision.
        # Limit only this local ray. The scene occlusion test above stays full.
        span = float(np.linalg.norm(np.ptp(points, axis=0)))
        offset = rv.view_location - obj.matrix_world.translation
        reach = offset.length + 2. * span * max(abs(v) for v in obj.matrix_world.to_scale())
        origin = view3d_utils.region_2d_to_origin_3d(region, rv, xy, clamp=reach)
    point, _, slot, _ = tree.ray_cast(matrix @ origin, local_dir)
    if slot is None:
        raise ValueError("未命中可见的原网格面，请换角度或靠近控制笼")
    verts = triplets[slot]
    if not surface.free[verts].any():
        raise ValueError("这里受遮罩保护，请换起笔位置")
    local = point
    transform = matrix.to_3x3()
    if posed is not None:
        # Only the hit comes from the posed mesh. Falloff and the key delta
        # stay in the mixed pre-armature frame, so skinning is never baked.
        local = barycentric_transform(point, *map(Vector, posed[verts]), *map(Vector, mixed[verts]))
        if not np.isfinite(local).all():
            raise ValueError("骨架变形导致面退化，请换一个位置")
        if drag:
            # Exact for rigid poses and uniform scale. Approximate the local
            # inverse near joints, without baking any pose into a shape key.
            transform = (_triangle_frame(mixed[verts]) @
                         _triangle_frame(posed[verts]).inverted() @ transform)
    if drag:
        return local, obj.matrix_world @ point, transform
    return int(owners[slot]), local


_PICK_MODES = {'smart', 'linked', 'face_set', 'material'}


def _selection(obj, state, hit=None):
    source = state.source
    params = dict(mode=source if source in _PICK_MODES else 'all',
                  mirror_x=state.mirror_x, grow=state.grow, feather=state.feather)
    if source == 'selected':
        params['selected'] = True
    if source == 'group' or state.limit_groups:
        names = [state.group, *(item.name for item in state.extra_groups)]
        if any(not name or obj.vertex_groups.get(name) is None for name in names):
            raise ValueError("请指定有效顶点组，或移除空白项")
        params['groups'] = list(dict.fromkeys(names))
    if source == 'set_id':
        params['face_sets'] = [state.set_id]
    if source == 'smart':
        params.update(angle=state.angle_limit, stop_sharp=state.stop_sharp,
                      stop_material=state.stop_material, stop_seams=state.stop_seams,
                      stop_face_sets=state.stop_face_sets)
    if hit is not None:
        index, local = hit
        params['seed_face'] = index
        params['center'] = list(local)
        if state.local_radius:
            params.update(radius=state.radius,
                          surface=state.surface, inner=state.inner)
    elif source in _PICK_MODES or state.local_radius:
        raise ValueError("请在视口中点取起笔位置")
    _run(obj, 'select', params)
    # Keep confirmed selection settings separate from the next proposed pick.
    state.picked = hit is not None
    if hit is not None:
        state.hit = hit[1]
    state.owner = str(obj.session_uid)


def _spec(context, obj, state):
    kind = state.brush
    ours = state.owner == str(obj.session_uid)
    # The stored selection owns the mirror policy, including after an undo.
    params = dict(kind=kind, strength=state.strength)
    if state.pivot == 'cursor' and kind in {'grab', 'scale', 'twist'}:
        params['center'] = list(obj.matrix_world.inverted() @ context.scene.cursor.location)
    elif state.pivot == 'hit' and kind in {'grab', 'scale', 'twist'}:
        if not (ours and state.picked):
            raise ValueError("先在模型上点取起笔处，或改用选区中心")
        params['center'] = list(state.hit)
    elif state.pivot == 'side' and kind in {'scale', 'twist'}:
        params['side_center'] = True
    if kind == 'grab':
        params['delta'] = list(state.delta)
    elif kind == 'scale':
        params['factors'] = list(state.factors)
    elif kind == 'inflate':
        params['distance'] = state.distance
    elif kind == 'smooth':
        params['iterations'] = state.iterations
        params['mode'] = state.smooth_mode
        if state.preserve_volume:
            params['preserve_volume'] = True
    elif kind == 'twist':
        params.update(axis={'X': [1, 0, 0], 'Y': [0, 1, 0], 'Z': [0, 0, 1]}[state.axis],
                      angle=state.angle)
    if state.midline_clearance > 0.:
        params['midline_clearance'] = state.midline_clearance
    if not state.rigid_follow:
        params['rigid_follow'] = False
    else:
        params['rigid_blend'] = state.rigid_blend
    return params


def _strength(self, context):
    """Only adjust an existing trial. Never create a stroke on panel redraw."""
    obj = context.object
    if not obj or obj.type != 'MESH' or obj.mode != 'OBJECT':
        return
    try:
        if _run(obj, 'status').get('pending'):
            _run(obj, 'adjust', {'strength': self.strength})
            self.notice = ""
            _redraw(context)
    except (RuntimeError, ValueError) as exc:
        self["strength"] = self.last_strength
        self.notice = str(exc)
    else:
        self.last_strength = self.strength


def _dirty(self, context):
    self.dirty = True


def _live_param(self, context):
    """Update numeric controls from the same pre-stroke shape as the slider."""
    obj = context.object
    if self.syncing or self.dirty or not obj or obj.type != 'MESH' or obj.mode != 'OBJECT':
        return
    try:
        if _run(obj, 'status').get('pending'):
            _run(obj, 'replace', _spec(context, obj, self))
            self.notice = ""
            _redraw(context)
    except (RuntimeError, ValueError) as exc:
        self.dirty = True
        self.notice = str(exc)


_AXES = [(c, c, "") for c in 'XYZ']


class ASW_BrushGroup(PropertyGroup):
    name: StringProperty(name="组")


class ASW_BrushSettings(PropertyGroup):
    source: EnumProperty(name="选取", items=[
        ('smart', "智能取面", "沿网格扩展，在设定的边界停下"),
        ('linked', "相连表面", "只沿连通的表面传播"),
        ('face_set', "点取面组", "点取已有雕刻面组"),
        ('material', "点取材质", "选取与起笔处同材质槽的表面"),
        ('selected', "已有选择", "先在编辑模式中选面或选环，再回到物体模式"),
        ('group', "顶点组", "保留顶点组的软权重"),
        ('set_id', "指定面组", "按雕刻面组编号选择"),
        ('all', "可见未遮罩区", "整片调整或限定体积半径")])
    group: StringProperty(name="组")
    limit_groups: BoolProperty(name="限定顶点组", description="只保留当前选区与所列顶点组并集的交集")
    extra_groups: CollectionProperty(type=ASW_BrushGroup)
    set_id: IntProperty(name="面组", min=1, default=1)
    mirror_x: BoolProperty(name="X 对称", default=True)
    local_radius: BoolProperty(name="局部半径", default=False)
    radius: FloatProperty(name="半径", subtype='DISTANCE', default=.1, min=0., precision=6,
                          description="对象局部长度，按模型尺寸调整")
    inner: FloatProperty(name="实心范围", subtype='FACTOR', default=.25, min=0., max=1.)
    surface: BoolProperty(name="沿曲面", default=True, description="关闭后按体积覆盖前后表面")
    advanced: BoolProperty(name="选取边界")
    stop_sharp: BoolProperty(name="锐边", default=True)
    stop_material: BoolProperty(name="材质", default=True)
    stop_seams: BoolProperty(name="缝合边", default=True)
    stop_face_sets: BoolProperty(name="面组", default=True)
    angle_limit: FloatProperty(name="转角上限 (°)", min=0., max=180., default=45.)
    grow: IntProperty(name="扩缩", soft_min=-10, soft_max=10)
    feather: IntProperty(name="柔化", min=0, soft_max=20, default=2)
    brush: EnumProperty(name="笔刷", items=[
        ('grab', "抓取", "按局部轴移动，镜像抓取跟随点取侧。显式指定中心时由中心决定"),
        ('scale', "轮廓缩放", "分别调整长宽高，倍率 1 表示保持原样"),
        ('inflate', "充气与内收", "沿法线增减体积"),
        ('smooth', "平滑", "固定保护区，整理相邻表面"),
        ('twist', "扭转", "围绕选定轴渐变旋转")], update=_dirty)
    pivot: EnumProperty(name="中心", items=[
        ('region', "选区中心", "按当前影响范围定中心，X 对称时沿中轴"),
        ('side', "单侧重心", "X 对称时左右各自绕本侧选区重心缩放或扭转"),
        ('hit', "起笔处", "使用点取位置和镜像位置"),
        ('cursor', "三维游标", "使用当前三维游标")], update=_dirty)
    delta: FloatVectorProperty(name="移动", default=(0., 0., .01), subtype='TRANSLATION',
                               precision=6, update=_live_param)
    factors: FloatVectorProperty(name="倍率", default=(1.1, 1., 1.), min=.00001, precision=4,
                                 subtype='XYZ', update=_live_param)
    distance: FloatProperty(name="沿法线", default=.005, subtype='DISTANCE', precision=6, update=_live_param)
    iterations: IntProperty(name="重复", min=1, soft_max=20, default=3, update=_live_param)
    smooth_mode: EnumProperty(name="算法", items=[
        ('uniform', "均匀拉普拉斯", "经典平滑，保护区固定"),
        ('taubin', "保体积 Taubin", "正负交替平滑，防凸面塌缩"),
        ('tangential', "切平面松弛", "仅沿局部切平面均化边长，零体积流失"),
        ('delta_diffuse', "位移场正扩散", "仅平滑相对初始网格的增量，天然保留原有细节与折痕"),
        ('inverse_length', "逆边长加权", "缓解粗细布线交界处的拉偏"),
        ('cotangent', "余切加权", "按面角余切权重平滑，适合不均匀四边网")], default='uniform', update=_live_param)
    preserve_volume: BoolProperty(name="保体积回补", default=False, update=_live_param)
    angle: FloatProperty(name="扭角", default=.25, subtype='ANGLE', update=_live_param)
    axis: EnumProperty(name="旋转轴", items=_AXES, default='Z', update=_live_param)
    strength: FloatProperty(name="强度", default=1., soft_min=-1., soft_max=2.,
                            precision=3, update=_strength)
    midline_clearance: FloatProperty(name="中线间距", subtype='DISTANCE', default=0., min=0., precision=6,
                                     description="镜像或中线保护时与 X=0 保持的最小安全间距", update=_live_param)
    rigid_follow: BoolProperty(name="刚性跟随地标", default=True,
                               description="大形变形时保持已标记细部地标的原始尺度与轮廓", update=_live_param)
    rigid_blend: IntProperty(name="刚性过渡环", min=0, max=12, default=2,
                             description="刚性跟随区域外围平滑过渡到周边变形的边环数", update=_live_param)
    section_axis: EnumProperty(name="切面轴", items=_AXES, default='Z')
    factor: FloatProperty(name="位置", default=.5, min=0., max=1., subtype='FACTOR')
    flip: BoolProperty(name="反向")
    section_selection: BoolProperty(name="只看选区")
    tools: BoolProperty(name="面组与遮罩")
    cut: BoolProperty(name="截面观察")
    hit: FloatVectorProperty()
    picked: BoolProperty()
    owner: StringProperty()
    dirty: BoolProperty()
    syncing: BoolProperty()
    last_strength: FloatProperty(default=1.)
    notice: StringProperty()


def _state(context):
    return context.window_manager.asw_brush


class ASW_OT_brush_action(Operator):
    bl_idname = "agent_sculpt.brush_action"
    bl_label = "雕刻编辑"
    bl_options = {'INTERNAL'}
    action: StringProperty()
    option: StringProperty()

    def invoke(self, context, event):
        if self.action == "reset":
            return context.window_manager.invoke_confirm(self, event, title="恢复本次开始时的网格并退出？")
        return self.execute(context)

    def execute(self, context):
        obj, s = context.object, _state(context)
        a = self.action
        try:
            if not obj or obj.type != 'MESH':
                raise ValueError("先选取要编辑的网格")
            if a == 'group_add':
                s.extra_groups.add()
            elif a == 'group_remove':
                index = int(self.option)
                if not 0 <= index < len(s.extra_groups):
                    raise ValueError("该项已移除")
                s.extra_groups.remove(index)
            elif a == 'select':
                _selection(obj, s)
            elif a == 'accept' and s.dirty:
                raise ValueError("先从原形更新试笔，再确认")
            elif a in {'brush', 'replace'}:
                _run(obj, a, _spec(context, obj, s))
                s.dirty = False
                s.last_strength = s.strength
            elif a == 'cage':
                _run(obj, 'section', dict(whole=True, posed=False))
            elif a == 'section':
                _run(obj, a, dict(axis=s.section_axis, factor=s.factor, flip=s.flip,
                                  selection_only=s.section_selection))
            elif a == 'view':
                _run(obj, a, dict(mode=self.option))
            elif a in {'hide', 'mask', 'faceset'}:
                _run(obj, a, dict(op=self.option))
            elif a == 'rigid':
                payload = dict(op='clear') if self.option == 'clear' else dict(op=self.option, blend=s.rigid_blend)
                _run(obj, 'rigid', payload)
            else:
                _run(obj, a)
                if a == 'start':
                    s.owner = ""
                    s.picked = False
                    s.dirty = False
            s.notice = ""
            _redraw(context)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.notice = str(exc)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class ASW_OT_brush_pick(Operator):
    bl_idname = "agent_sculpt.brush_pick"
    bl_label = "视口选取与抓取"
    bl_description = "在模型上左键取面，右键或 Esc 退出"
    bl_options = {'INTERNAL', 'BLOCKING'}
    drag: BoolProperty(default=False)

    def invoke(self, context, event):
        self._area = context.area
        self._obj = context.object
        if not self._obj or self._obj.type != 'MESH' or self._obj.mode != 'OBJECT':
            return {'CANCELLED'}
        self._region = None
        self._trial = False
        context.window.cursor_modal_set('CROSSHAIR')
        self._area.header_text_set("左键拖动抓取，松开后可调整强度，Esc 取消" if self.drag
                                   else "左键点取可见表面，Esc 取消")
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _end(self, context, abort=False):
        context.window.cursor_modal_restore()
        self._area.header_text_set(None)
        if abort and self._trial:
            self._trial = False
            try:
                _run(self._obj, 'cancel')
            except (ValueError, RuntimeError) as exc:
                _state(context).notice = str(exc)
                self.report({'ERROR'}, str(exc))
        _redraw(context)
        return {'CANCELLED'} if abort else {'FINISHED'}

    def modal(self, context, event):
        s = _state(context)
        try:
            if (event.type in {'RIGHTMOUSE', 'ESC', 'WINDOW_DEACTIVATE'}
                    or context.object != self._obj or context.area != self._area):
                return self._end(context, True)
            if self._region is None:
                if event.type != 'LEFTMOUSE' or event.value != 'PRESS':
                    return {'RUNNING_MODAL'}
                self._region = next((r for r in self._area.regions if r.type == 'WINDOW'
                                     and 0 <= event.mouse_x - r.x < r.width
                                     and 0 <= event.mouse_y - r.y < r.height), None)
                if not self._region:
                    return self._end(context, True)
                r = self._region
                xy = (event.mouse_x - r.x, event.mouse_y - r.y)
                with context.temp_override(area=self._area, region=r):
                    if not self.drag:
                        s.picked = False
                    hit = _pick(context, self._obj, r, xy, drag=self.drag)
                    if not self.drag:
                        _selection(self._obj, s, hit)
                    else:
                        self._origin, self._world, self._to_cage = hit
                        self._start = view3d_utils.region_2d_to_location_3d(
                            r, context.region_data, xy, self._world)
                s.notice = ""
                return {'RUNNING_MODAL'} if self.drag else self._end(context)
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                return self._end(context, not self._trial)
            if event.type == 'MOUSEMOVE':
                r = self._region
                xy = (event.mouse_x - r.x, event.mouse_y - r.y)
                with context.temp_override(area=self._area, region=r):
                    target = view3d_utils.region_2d_to_location_3d(r, context.region_data, xy, self._world)
                    delta = self._to_cage @ (target - self._start)
                    if not self._trial and not delta.length_squared:
                        return {'RUNNING_MODAL'}
                    params = dict(kind="grab", delta=list(delta), center=list(self._origin),
                                  strength=s.strength)
                    _run(self._obj, 'replace' if self._trial else 'brush', params)
                    self._trial = True
                    s.syncing = True
                    try:
                        s.brush, s.delta, s.pivot = 'grab', delta, 'hit'
                    finally:
                        s.syncing = False
                    s.hit, s.picked, s.owner = self._origin, True, str(self._obj.session_uid)
                    s.last_strength, s.dirty = s.strength, False
                _redraw(context)
            return {'RUNNING_MODAL'}
        except (RuntimeError, ValueError) as exc:
            s.notice = str(exc)
            self.report({'WARNING'}, str(exc))
            return self._end(context, True)


def _button(layout, action, label, option=""):
    op = layout.operator("agent_sculpt.brush_action", text=label)
    op.action, op.option = action, option


def _pair(layout, action, choices):
    row = layout.row(align=True)
    for option, label in choices:
        _button(row, action, label, option)


class ASW_PT_brush(Panel):
    bl_idname = "ASW_PT_brush"
    bl_label = "多尺度雕刻"
    bl_category = "雕刻编辑"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'

    def draw(self, context):
        obj, s, box = context.object, _state(context), self.layout
        if not obj or obj.type != 'MESH':
            box.label(text="先选取要编辑的网格")
            return
        try:
            status = _run(obj, 'status')
        except (ValueError, RuntimeError) as exc:
            box.label(text=str(exc), icon='ERROR')
            return
        box.label(text=obj.name, icon='MESH_DATA')
        if s.notice:
            for line in textwrap.wrap(s.notice, max(12, context.region.width // 16)):
                box.label(text=line)
        if status.get('section'):
            box.label(text="截面观察中，退出后可继续编辑")
            _button(box, 'unsection', "恢复完整视图")
            return
        if obj.mode != 'OBJECT':
            box.label(text="完成选取后回到物体模式")
            return
        if not status.get('active'):
            _button(box, 'start', "开始可回退编辑")
            return
        pending = status.get('pending')
        if pending:
            box.label(text="试笔中，请确认或撤回后再保存",icon='INFO')
        if not pending:
            sel = box.box()
            sel.prop(s, 'source')
            if s.source != 'group':
                sel.prop(s, 'limit_groups')
            if s.source == 'group' or s.limit_groups:
                sel.prop_search(s, 'group', obj, 'vertex_groups')
                for i, item in enumerate(s.extra_groups):
                    row = sel.row(align=True)
                    row.prop_search(item, 'name', obj, 'vertex_groups', text="并入")
                    _button(row, 'group_remove', "移除", str(i))
                _button(sel, 'group_add', "并入顶点组")
            if s.source == 'set_id':
                sel.prop(s, 'set_id')
            row = sel.row(align=True)
            row.prop(s, 'mirror_x')
            row.prop(s, 'local_radius')
            if s.local_radius:
                row = sel.row(align=True)
                row.prop(s, 'radius')
                row.prop(s, 'surface')
                sel.prop(s, 'inner', slider=True)
            row = sel.row(align=True)
            row.prop(s, 'grow')
            row.prop(s, 'feather')
            if s.source == 'smart':
                sel.prop(s, 'advanced', toggle=True)
                if s.advanced:
                    sel.prop(s, 'angle_limit')
                    grid = sel.grid_flow(columns=2, align=True)
                    for key in ('stop_face_sets', 'stop_material', 'stop_sharp', 'stop_seams'):
                        grid.prop(s, key)
            if s.source in _PICK_MODES or s.local_radius:
                sel.operator("agent_sculpt.brush_pick", text="点取并预览范围").drag = False
            else:
                _button(sel, 'select', "预览范围")
        views = [('solid', "实体"), ('wire', "线框"), ('weights', "范围"),
                 ('face_sets', "面组"), ('mask', "遮罩")]
        if status.get('rigid_verts', 0) > 0:
            views.append(('rigid', "刚性"))
        _pair(box, 'view', views)
        if status.get('selection') or pending:
            brush = box.box()
            if not pending:
                brush.label(text="使用上次预览的范围")
                brush.operator("agent_sculpt.brush_pick", text="在视口拖动抓取").drag = True
            brush.prop(s, 'brush')
            if s.brush in {'grab', 'scale', 'twist'}:
                brush.prop(s, 'pivot')
            for prop in dict(grab=['delta'], scale=['factors'],
                             smooth=['smooth_mode', 'iterations', 'preserve_volume'],
                             inflate=['distance'], twist=['axis', 'angle'])[s.brush]:
                brush.prop(s, prop)
            brush.prop(s, 'midline_clearance')
            if status.get('rigid_verts', 0) > 0:
                row = brush.row(align=True)
                row.prop(s, 'rigid_follow')
                if s.rigid_follow:
                    row.prop(s, 'rigid_blend')
            strength = brush.row()
            strength.enabled = not pending or not s.dirty
            strength.prop(s, 'strength', slider=True)
            if not pending:
                _button(brush, 'brush', "试笔")
            else:
                if s.dirty:
                    _button(brush, 'replace', "从原形更新试笔")
                row = brush.row(align=True)
                ok = row.row(align=True)
                ok.enabled = not s.dirty
                _button(ok, 'accept', "确认")
                _button(row, 'cancel', "撤回试笔")
        if not pending:
            row = box.row(align=True)
            for key, name in [('undo', "撤回上一步"), ('redo', "重做")]:
                button = row.row(align=True)
                button.enabled = status.get(key, True)
                _button(button, key, name)
            box.prop(s, 'tools', toggle=True)
            if s.tools:
                tools = box.box()
                _button(tools, 'faceset', "将范围设为新面组")
                _pair(tools, 'mask', [('isolate', "只改范围内"), ('protect', "保护范围内")])
                _pair(tools, 'mask', [('invert', "反转"), ('smooth', "柔化"), ('clear', "清除")])
                row = tools.row(align=True)
                _button(row, 'mask', "恢复原遮罩", "restore")
                _button(row, 'faceset', "恢复原面组", "restore")
                _pair(tools, 'hide', [('outside', "隔离"), ('inside', "隐藏"), ('show', "全显")])
                _button(tools, 'hide', "隐藏遮罩区", "masked")
                _pair(tools, 'rigid', [('set', "设为刚性跟随"), ('add', "追加刚性区"), ('clear', "清除刚性区")])
                tools.prop(s, 'rigid_blend')
        box.prop(s, 'cut', toggle=True)
        if s.cut:
            view = box.box()
            row = view.row(align=True)
            row.prop(s, 'section_axis')
            row.prop(s, 'flip')
            view.prop(s, 'factor', slider=True)
            view.prop(s, 'section_selection')
            _button(view, 'section', "剖开并高亮边界")
            _button(view, 'cage', "查看未遮罩的原笼线框")
        if not pending:
            row = box.row(align=True)
            _button(row, 'finish', "保留并结束")
            _button(row, 'reset', "复原并退出")


_CLASSES = (ASW_BrushGroup, ASW_BrushSettings, ASW_OT_brush_action, ASW_OT_brush_pick, ASW_PT_brush)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.asw_brush = PointerProperty(type=ASW_BrushSettings, options={'SKIP_SAVE'})


def unregister():
    del bpy.types.WindowManager.asw_brush
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
