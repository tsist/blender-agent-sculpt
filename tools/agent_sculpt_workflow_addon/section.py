"""Inspect the existing control cage with Blender's native Edit Mode overlays.

The plane only decides which side to hide. The highlighted rim follows existing
edges, not a calculated intersection curve. Leave inspection before saving.
"""
import numpy as np

from .influence import _Surface, _read


def _visible(surface, params, weights, *, cage=None):
    m = surface.mesh
    axis = params.get("axis", "Z")
    factor = params.get("factor", .5)
    flip = params.get("flip", False)
    selected = params.get("selection_only", False)
    if axis not in ("X", "Y", "Z") or type(factor) not in (int, float) or not 0 <= factor <= 1:
        raise ValueError("截面需指定局部 X、Y、Z 轴及 0 至 1 的位置")
    if type(flip) is not bool or type(selected) is not bool:
        raise ValueError("截面翻转和仅选区须使用布尔值")
    scope = surface.free > 0
    if selected:
        if weights is not None:
            w = np.asarray(weights, dtype=float)
            if w.shape != (surface.n,) or not np.isfinite(w).all():
                raise ValueError("截面选区与当前网格不一致")
            scope &= w > 0.
        else:
            picks = _read(m.vertices, "select", bool)
            picks[surface.edges[_read(m.edges, "select", bool)]] = True
            picks |= surface.members(_read(m.polygons, "select", bool))
            scope &= picks
    if not scope.any():
        raise ValueError("没有可见且未被遮罩锁定的截面范围")
    coords = cage if isinstance(cage, np.ndarray) else _read(
        m.vertices if cage is None else cage, "co", np.float32, 3)
    co = coords[:, "XYZ".index(axis)]
    lo, hi = float(co[scope].min()), float(co[scope].max())
    cut = lo + factor * (hi - lo)
    if params.get('whole'):
        half = np.ones(surface.n,bool)
    else:
        half = co >= cut if flip else co <= cut
    keep = scope & half
    if not keep.any():
        raise ValueError("截面处没有可见网格，请移动截面")
    loops = surface.loops
    owners = surface.owners
    edge_id = _read(m.loops, "edge_index")
    faces = ~surface.hidden_faces
    faces[owners[~keep[loops]]] = False
    visible = np.zeros(len(m.edges), bool)
    visible[edge_id[faces[owners]]] = True
    # At an extreme, a perfectly valid view can consist of a selected loop
    # or just selected vertices. Keep those in the actual edit mesh.
    if not faces.any():
        visible = keep[surface.edges].all(axis=1)
        return keep, visible, faces, visible.copy(), keep
    used = surface.members(faces)
    crossing = np.zeros(surface.nf, bool)
    crossing[owners[~half[loops]]] = True
    border = np.zeros(len(m.edges), bool)
    border[edge_id[crossing[owners]]] = True
    rim = visible & border
    if not rim.any():
        # Open outlines, including the edges exposed by a sculpt mask.
        rim = np.bincount(edge_id[faces[owners]], minlength=len(m.edges)) == 1
    highlight = np.zeros(surface.n, bool)
    highlight[surface.edges[rim]] = True
    if not rim.any():
        highlight = used & _read(m.vertices, "select", bool)
    return used, visible, faces, rim, highlight


def _set_view(state, owner, **changes):
    for key, value in changes.items():
        if hasattr(owner, key) and getattr(owner, key) != value:
            state["restore"].append((owner, key, getattr(owner, key)))
            setattr(owner, key, value)


def _mode(value):
    import bpy
    if bpy.ops.object.mode_set(mode=value) != {"FINISHED"}:
        raise RuntimeError("无法切换截面观察模式")


def _capture(mesh):
    return [(_read(items, "hide", bool), _read(items, "select", bool))
            for items in (mesh.vertices, mesh.edges, mesh.polygons)]


def _restore(mesh, state):
    if any(not np.array_equal(a,b) for a,b in zip(_topology(mesh),state["topology"])):
        raise RuntimeError("观察期间拓扑已变化，拒绝写回旧选区")
    for items, (hidden, _) in zip((mesh.vertices, mesh.edges, mesh.polygons), state["flags"]):
        if len(items) != len(hidden):
            raise RuntimeError("观察期间网格拓扑已改变，原选区无法安全恢复")
    for key, index in (("hide", 0), ("select", 1)):
        for attr, flags in zip(("vertices", "edges", "polygons"), state["flags"]):
            items = getattr(mesh, attr)
            if len(items) and not np.array_equal(_read(items, key, bool), flags[index]):
                items.foreach_set(key, flags[index])
    # Blender sometimes creates an all-false layer on leaving Edit Mode.
    # Remove only layers introduced by this inspection and only when cleared.
    for name in (".hide_vert", ".hide_edge", ".hide_poly",
                 ".select_vert", ".select_edge", ".select_poly"):
        a = mesh.attributes.get(name)
        if name not in state["attributes"] and a is not None and not _read(a.data, "value", bool).any():
            mesh.attributes.remove(a)
    if state["active_face"] is not None and mesh.polygons.active != state["active_face"]:
        mesh.polygons.active = state["active_face"]
    mesh.update()


def _topology(mesh):
    return (_read(mesh.edges,"vertices",width=2), _read(mesh.loops,"vertex_index"),
            _read(mesh.polygons,"loop_start"))


def enter(obj, params, weights=None):
    """Enter an object-local cutaway. False flip keeps the lower half.

    Optional selection_only limits both the extent and displayed surface to
    the supplied influence, or to the native mesh selection if not supplied.
    """
    import bpy
    import bmesh
    ctx = bpy.context
    space = ctx.space_data
    if (space is None or space.type != "VIEW_3D" or ctx.active_object != obj
            or ctx.mode != "OBJECT" or obj.type != "MESH"):
        raise ValueError("请在三维视口的物体模式下激活待观察网格")
    mesh = obj.data
    if mesh.users - int(mesh.use_fake_user) != 1 or mesh.library or obj.library:
        raise ValueError("截面观察需要独立的本地网格副本")
    # Inspect the cage without revealing protected or temporarily hidden sheets.
    surface = _Surface(obj, True)
    key = obj.active_shape_key
    cage = key.data if key else mesh.vertices
    posed = params.get('posed', True)
    if type(posed) is not bool:
        raise ValueError("posed 应使用布尔值")
    if posed:
        from .brush_ui import _armature_cage
        from .workbench import _relative_offsets, _coords
        skin = _armature_cage(ctx, obj)
        if skin is not None:
            cage = skin
        elif key:
            cage = _coords(mesh.shape_keys.reference_key.data)
            mix = _relative_offsets(obj)
            if mix is not None:
                cage = cage + mix
    vertices, edges, faces, rim, highlight = _visible(surface, params, weights, cage=cage)
    state = dict(obj=obj, mesh=mesh, flags=_capture(mesh), active_face=getattr(mesh.polygons, "active", None),
                 attributes=set(mesh.attributes.keys()), topology=_topology(mesh),
                 restore=[], selected=list(ctx.selected_objects),
                 mode=tuple(ctx.tool_settings.mesh_select_mode), active=False, closed=False)
    try:
        # Prevent Blender from entering multi-object Edit Mode.
        for other in state["selected"]:
            if other != obj:
                other.select_set(False)
        obj.select_set(True)
        if key:
            _set_view(state, obj, use_shape_key_edit_mode=posed)
        for modifier in obj.modifiers:
            if posed and modifier.type == 'ARMATURE' and modifier.show_viewport and modifier.object:
                _set_view(state, modifier, show_in_editmode=True, show_on_cage=True)
            elif modifier.show_in_editmode and not modifier.is_property_readonly("show_in_editmode"):
                _set_view(state, modifier, show_in_editmode=False)
        _set_view(state, space.overlay, show_overlays=True, show_edges=True,
                  show_bones=False, show_extras=False, show_relationship_lines=False,
                  show_face_center=False, show_face_orientation=False,
                  show_edge_seams=False, show_edge_sharp=False, show_edge_crease=False,
                  show_edge_bevel_weight=False, show_wireframes=False)
        _set_view(state, space.shading, type="SOLID", show_xray=bool(params.get("xray", False)))
        edge_mode = bool(rim.any())
        ctx.tool_settings.mesh_select_mode = (not edge_mode, edge_mode, False)
        _mode("EDIT")
        state["active"] = True
        bm = bmesh.from_edit_mesh(mesh)
        bm.select_history.clear()
        for elements, visible, pick in ((bm.faces, faces, None), (bm.edges, edges, rim),
                                         (bm.verts, vertices, highlight)):
            for i, (element, show) in enumerate(zip(elements, visible)):
                element.hide = not show
                element.select = bool(pick is not None and pick[i])
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        ctx.area.tag_redraw()
        return state
    except Exception:
        leave(obj, state)
        raise


def leave(obj, state):
    """Restore the original selection, visibility, edit display and viewport."""
    import bpy
    ctx = bpy.context
    if state["closed"]:
        return
    if state["obj"] != obj or state["mesh"] != obj.data or ctx.active_object != obj:
        raise RuntimeError("截面观察目标已切换，请切回原物体后退出")
    if obj.mode == "EDIT":
        _mode("OBJECT")
    if obj.mode != "OBJECT":
        raise RuntimeError("退出截面观察前请切回物体模式")
    try:
        ctx.tool_settings.mesh_select_mode = state["mode"]
        if state["active"]:
            _restore(obj.data, state)
    finally:
        for owner, name, old in reversed(state["restore"]):
            setattr(owner, name, old)
        obj.select_set(obj in state["selected"])
        for other in state["selected"]:
            if other != obj:
                other.select_set(True)
        state["closed"] = True
        if ctx.area:
            ctx.area.tag_redraw()
