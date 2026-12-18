"""Read-only object users and explicit FACE indices for the view-mark receiver.

Subset of the hard-surface edit_scope, selector_spec and selection routines.
No operation dispatch, edit-mode writes, selection changes or mesh saving.
"""
from collections import deque
from contextlib import contextmanager
import hashlib
import json
import math
import struct

import bmesh
import bpy

DOMAINS = {"VERT": "verts", "EDGE": "edges", "FACE": "faces"}


def _consumers(source, paths=None):
    """Walk reverse ID links once, including driver owners and nested instances."""
    graph = bpy.data.user_map()
    # UI state and library bookkeeping do not evaluate the selected data.
    administrative = (bpy.types.WindowManager, bpy.types.Screen, bpy.types.WorkSpace, bpy.types.Library)
    previous, pending = {source: None}, deque([source])
    scenes, dependents = set(), set()
    while pending:
        current = pending.popleft()
        if isinstance(current, bpy.types.Scene):
            scenes.add(current)
        if isinstance(current, bpy.types.Object) and current != source:
            dependents.add(current.name)
        users = set(graph.get(current, ()))
        # Master collections are embedded IDs, not necessarily keys in user_map.
        if isinstance(current, bpy.types.Object):
            users.update(current.users_scene)
        elif isinstance(current, bpy.types.Collection):
            users.update(s for s in bpy.data.scenes
                         if current == s.collection or current in s.collection.children_recursive)
        for consumer in users:
            if consumer in previous or isinstance(consumer, administrative):
                continue
            previous[consumer] = current
            pending.append(consumer)
    if paths is not None:
        for scene in scenes:
            node, chain = scene, []
            while node is not None:
                chain.append(f"{node.bl_rna.identifier}:{node.name}")
                node = previous[node]
            paths[scene] = " -> ".join(reversed(chain))
    return scenes, sorted(dependents)


def affected(obj):
    """Read only. A single object can be linked to several scenes with one Mesh user."""
    others = sorted(other.name for other in bpy.data.objects
                    if obj.data is not None and other != obj and other.data == obj.data)
    scenes, dependents = _consumers(obj)
    return {"scenes": sorted(scene.name for scene in scenes),
            "direct_scenes": sorted(scene.name for scene in obj.users_scene),
            "object_dependents": dependents,
            "data_users": sorted([obj.name, *others]) if obj.data is not None else [],
            "collections": sorted(c.name for c in obj.users_collection)}


@contextmanager
def _mesh_access(obj):
    if obj is None or obj.type != "MESH":
        raise ValueError("A mesh object is required")
    in_edit = obj.mode == "EDIT"
    if in_edit:
        editing = bpy.context.objects_in_mode
        if len(editing) != 1 or editing[0] != obj:
            raise ValueError("Select exactly one mesh in Edit Mode")
        mesh = bmesh.from_edit_mesh(obj.data)
    elif obj.mode == "OBJECT":
        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
    else:
        raise ValueError("Use Object Mode or single-object Edit Mode")
    try:
        for name in DOMAINS.values():
            sequence = getattr(mesh, name)
            sequence.ensure_lookup_table()
            sequence.index_update()
        yield mesh, in_edit
    finally:
        if not in_edit:
            mesh.free()


def _topology(mesh):
    contents = {
        "vertices": len(mesh.verts),
        "edges": [[v.index for v in edge.verts] for edge in mesh.edges],
        "faces": [[loop.vert.index for loop in face.loops] for face in mesh.faces],
    }
    serialized = json.dumps(contents, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _indexed(sequence, index, domain):
    if type(index) is not int or not 0 <= index < len(sequence):
        raise ValueError(f"{domain} index is invalid: {index!r}")
    return sequence[index]


def _visible(element):
    if element.hide:
        raise ValueError(f"Selection refers to a hidden element at index {element.index}")
    return element


def _region_digest(obj, mesh, domain, indices, topology, history):
    """Bind selected coordinates and transform without freezing unrelated vertices."""
    # Blender stores only the individually picked suffix after box/lasso selection.
    # Preserve that suffix, including the last active element, for explicit replay.
    picked = set(history)
    order = [i for i in sorted(indices) if i not in picked] + list(history)
    header = [2, obj.name, topology, domain, order, [list(row) for row in obj.matrix_world]]
    digest = hashlib.sha256(json.dumps(header, separators=(",", ":"), allow_nan=False).encode("utf8"))
    elements = [_indexed(getattr(mesh, DOMAINS[domain]), i, domain) for i in indices]
    vertices = elements if domain == "VERT" else {v for element in elements for v in element.verts}
    for v in sorted(vertices, key=lambda x: x.index):
        if not all(math.isfinite(x) for x in v.co):
            raise ValueError("Non-finite coordinate in selected region")
        digest.update(struct.pack("<I3f", v.index, *v.co))
    return digest.hexdigest()


def face_selection(obj, indices):
    """Resolve ordered control faces. Preserve pick order separately from sorted members."""
    if obj is None or obj.mode != "OBJECT":
        raise ValueError("Pinpoint requires Object Mode")
    if not isinstance(indices, (list, tuple)) or not indices:
        raise ValueError("Expected a nonempty list of face indices")
    bpy.context.view_layer.update()
    with _mesh_access(obj) as (mesh, _):
        topology = _topology(mesh)
        selection = {_indexed(mesh.faces, index, "FACE") for index in indices}
        if len(selection) != len(indices):
            raise ValueError("Explicit selection indices must be unique")
        members = sorted(_visible(element).index for element in selection)
        order = list(indices)
        result = dict(object=obj.name, mesh=obj.data.name, count=len(members), selector_kind="indices",
                      affected=affected(obj), domain="FACE", indices=members, topology_sha256=topology,
                      region_sha256=_region_digest(obj, mesh, "FACE", members, topology, order))
        if order != members:
            result["selection_history"] = order
        return result
