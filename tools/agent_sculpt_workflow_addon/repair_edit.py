"""Only called on a newly copied Mesh. No writes to the source object or its data."""
import bpy
import numpy as np

from .repair_scan import _FORMATS, require


def _face(m, i, verts, edges, uv, material, smooth, select):
    f = m.polygons[i]
    f.loop_start = i * 3
    f.use_smooth = smooth
    if material or "material_index" in m.attributes:
        f.material_index = material
    f.select = select
    for j, (v, e) in enumerate(zip(verts, edges)):
        li = i*3+j
        m.loops[li].vertex_index = v
        m.loops[li].edge_index = e
        for name, values in uv.items():
            m.uv_layers[name].data[li].uv = values[j]


def _reencode(m, old, pivots, expected):
    """Encode only the affected fans, retaining all other packed normals bit-for-bit."""
    selected = np.flatnonzero(np.isin(old.t, list(pivots)).any(axis=1)).tolist()
    selected.extend(range(old.nf, len(m.polygons)))
    verts = sorted({v for f in selected for v in m.polygons[f].vertices})
    remap = {v:i for i,v in enumerate(verts)}
    loops = [li for f in selected for li in m.polygons[f].loop_indices]
    require(len(loops) <= 8192, "fan too complex for local normal reencoding")
    proxy = bpy.data.meshes.new("Local normal check")
    try:
        proxy.from_pydata([tuple(m.vertices[v].co) for v in verts], [],
                          [[remap[v] for v in m.polygons[f].vertices] for f in selected])
        proxy.update()
        for i, f in enumerate(selected):
            proxy.polygons[i].use_smooth = m.polygons[f].use_smooth
        expected_normals = []
        for i, li in enumerate(loops):
            require(verts[proxy.loops[i].vertex_index] == m.loops[li].vertex_index, "proxy loop mismatch")
            proxy.edges[proxy.loops[i].edge_index].use_edge_sharp = m.edges[m.loops[li].edge_index].use_edge_sharp
            expected_normals.append(tuple(expected[li] if li in expected else old.normals[li]))
        proxy.normals_split_custom_set(expected_normals)
        packed = proxy.attributes["custom_normal"].data
        target = m.attributes["custom_normal"].data
        for i, li in enumerate(loops):
            if m.loops[li].vertex_index in pivots:
                target[li].value = packed[i].value[:]
        m.update()
        error = max(float(np.linalg.norm(np.array(m.corner_normals[li].vector)-expected_normals[i]))
                    for i,li in enumerate(loops) if m.loops[li].vertex_index in pivots)
        require(error <= .001, "normal reencoding failed")
        return error
    finally:
        bpy.data.meshes.remove(proxy)


def _split(m, old, changes):
    splits = changes["splits"]
    count = len(splits)
    m.vertices.add(count)
    m.edges.add(2 * count)
    m.loops.add(3 * count)
    m.polygons.add(count)
    for row in splits:
        m.polygons[row["new_face"]].loop_start = row["new_face"] * 3
    pivots, expected = set(), {}
    for row in splits:
        a, b, c, j, x = [row[k] for k in ("from_vertex","to_vertex","opposite","coincident","new_vertex")]
        f, child, ib = row["parent"], row["new_face"], row["loop"]
        ia, ic = 3*f + (ib-1)%3, 3*f + (ib+1)%3
        ea = row["old_edge"]
        eb = int(old.ei.ravel()[ib])
        ex, ez = row["new_edges"]
        pivots.update((a,b,c,x))
        m.vertices[x].co = m.vertices[j].co
        m.vertices[x].select = m.vertices[a].select
        m.edges[ea].vertices = (a,x)
        m.edges[ex].vertices = (x,b)
        m.edges[ez].vertices = (c,x)
        m.edges[ex].select = m.edges[ez].select = m.edges[ea].select
        if "sharp_edge" in old.buffers:
            m.edges[ex].use_edge_sharp = m.edges[ea].use_edge_sharp
        if "uv_seam" in old.buffers:
            m.edges[ex].use_seam = m.edges[ea].use_seam
        uv = {}
        for name in old.uv:
            value = row["uv"][name]
            m.uv_layers[name].data[ib].uv = value
            uv[name] = [value,old.buffers[name][ib],old.buffers[name][ic]]
        m.loops[ib].vertex_index = x
        m.loops[ib].edge_index = ez
        _face(m, child, (x,b,c), (ex,eb,ez), uv, row["material"], row["smooth"], m.polygons[f].select)
        if old.state["custom_normals"]:
            t = row["fraction"]
            normal = old.normals[ia].astype(float)*(1.-t) + old.normals[ib]*t
            require(np.linalg.norm(normal) > .5, "conflicting endpoint normals")
            expected[ib] = expected[child*3] = normal / np.linalg.norm(normal)
            expected[child*3+1] = old.normals[ib]
            expected[child*3+2] = old.normals[ic]
    m.update()
    require(not m.validate(clean_customdata=False), "split created invalid mesh")
    return _reencode(m, old, pivots, expected) if old.state["custom_normals"] else None


def keep_indices(old, ch):
    faces = np.delete(np.arange(old.nf, dtype=np.int32), ch["removed_faces"])
    edges = np.delete(np.arange(old.ne, dtype=np.int32), ch["removed_edges"])
    loops = (faces[:,None]*3 + np.arange(3, dtype=np.int32)).ravel()
    return {"FACE":faces, "EDGE":edges, "CORNER":loops, "POINT":slice(None)}


def surviving(old, keep, name):
    values = old.buffers[name][keep[old.domains[name]]]
    if name == ".corner_edge":
        remap = np.full(old.ne, -1, dtype=np.int32)
        remap[keep["EDGE"]] = np.arange(len(keep["EDGE"]))
        values = remap[values]
        require((values >= 0).all(), "removed edge still referenced")
    return values


def _bridge(m, old, ch):
    # Surviving faces, corners and edges keep their relative source order.
    keep = keep_indices(old, ch)
    m.clear_geometry()
    m.vertices.add(old.n)
    m.edges.add(old.ne - 3)
    m.loops.add((old.nf-2)*3)
    m.polygons.add(old.nf - 2)
    m.polygons.foreach_set("loop_start", np.arange(0, (old.nf-2)*3, 3, dtype=np.int32))
    for name in old.uv:
        if name not in m.uv_layers:
            m.uv_layers.new(name=name, do_init=False)
    for name in old.buffers:
        attr = old.mesh.attributes[name]
        if name not in m.attributes:
            m.attributes.new(name=name, type=attr.data_type, domain=attr.domain)
        data = surviving(old, keep, name)
        m.attributes[name].data.foreach_set(_FORMATS[attr.data_type][0], data.ravel())
    for uv in old.mesh.uv_layers:
        if uv.active_render:
            m.uv_layers[uv.name].active_render = True
        if uv.active_clone:
            m.uv_layers[uv.name].active_clone = True
    if old.uv:
        m.uv_layers.active_index = old.mesh.uv_layers.active_index


def edit(m, old, ch):
    if ch["kind"] == "seam":
        return _split(m, old, ch)
    if ch["kind"] == "hole":
        m.loops.add(3)
        m.polygons.add(1)
        _face(m, old.nf, ch["vertices"], ch["edges"], ch["uv"], ch["material"], ch["smooth"], False)
    else:
        _bridge(m, old, ch)
    m.update()
    require(not m.validate(clean_customdata=False), "invalid patch")
    if ch.get("normal_witnesses"):
        expected = {old.nf*3+i: w["normal"] for i,w in enumerate(ch["normal_witnesses"])}
        return _reencode(m, old, set(ch["vertices"]), expected)
    return None
