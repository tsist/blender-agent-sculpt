"""Read-only Blender 5.3 mesh identity for comparing independent snapshots.

Call snapshot(obj) on an original, flushed object after updating the view layer.
diff(a, b) returns changed field names, including individual names under hashes.
The caller retains the source file digest separately. No pointer addresses or
session identifiers are persisted. These are stored-data checks, not a proof of
evaluated geometry equality or of the absence of hidden external dependencies.
"""
import hashlib
import json
import struct

import bpy
import numpy as np


_SCHEMA = 1
_FIELDS = ('topology', 'position', 'uv', 'attributes', 'weights', 'shape_keys',
           'drivers', 'armature', 'modifiers', 'materials', 'dependencies')
_UI = {'select', 'select_head', 'select_tail', 'is_active', 'show_expanded',
       'show_options', 'show_preview', 'show_texture', 'show_name', 'show_group_colors',
       'show_in_front', 'show_wire', 'hide_select', 'use_select', 'is_valid',
       'location_absolute', 'color_tag'}
_BUILTINS = {'position', '.edge_verts', '.corner_vert', '.corner_edge', 'material_index'}
_SELECTION = {'.select_vert', '.select_edge', '.select_poly', '.select_face',
              '.uv_select_vert', '.uv_select_edge', '.uv_select_face'}


def _sha(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, allow_nan=False,
                          sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()


def _block(seq, field, width=1, dtype=np.int32):
    # foreach_get requires one complete contiguous destination. Keep only one
    # column in memory. Never build a list of Python vertices or a second copy.
    buf = np.empty(len(seq) * width, dtype=dtype)
    if len(buf):
        seq.foreach_get(field, buf)
    h = hashlib.sha256()
    for offset in range(0, len(buf), 262144):
        part = buf[offset:offset + 262144]
        if part.dtype.kind == 'f' and not np.isfinite(part).all():
            raise ValueError('non-finite data in ' + field)
        h.update(memoryview(part).cast('B'))
    return h.hexdigest()


def _id(item):
    if item is None:
        return None
    lib = item.library
    return [item.bl_rna.identifier, item.name, lib.filepath if lib else None]


def _plain(v):
    if v is None or isinstance(v, (int, float, str, bool)):
        return v
    if isinstance(v, bpy.types.ID):
        return _id(v)
    if isinstance(v, bytes):
        return ['bytes', hashlib.sha256(v).hexdigest()]
    if isinstance(v, set):
        return sorted(v)
    if hasattr(v, 'keys'):
        return {k: _plain(v[k]) for k in v.keys()}
    return [_plain(x) for x in v]


def _custom(x):
    try:
        names = list(x.keys())
    except (AttributeError, TypeError):
        return {}
    return {k: _plain(x[k]) for k in names if k != '_RNA_UI'}


def _props(x, omit=()):
    data = {}
    for p in x.bl_rna.properties:
        k = p.identifier
        if p.is_readonly or k in _UI or k in omit or p.type == 'COLLECTION':
            continue
        val = getattr(x, k)
        if p.type == 'POINTER' and val is not None and not isinstance(val, bpy.types.ID):
            # Bones are RNA members, not IDs.
            if hasattr(val, 'name'):
                data[k] = val.name
            continue
        data[k] = _plain(val)
    return data


def _attrs(mesh, skip):
    out = []
    for att in mesh.attributes:
        if att.name in skip or att.name in _BUILTINS or att.name in _SELECTION:
            continue
        fields = {}
        seq = att.data
        if len(seq):
            for p in seq[0].bl_rna.properties:
                k = p.identifier
                if p.type == 'STRING':
                    h = hashlib.sha256()
                    for v in seq:
                        raw = getattr(v, k)
                        if isinstance(raw, str):
                            raw = raw.encode('utf8')
                        h.update(struct.pack('<Q', len(raw)))
                        h.update(raw)
                    fields[k] = h.hexdigest()
                elif p.type in ('BOOLEAN', 'FLOAT', 'INT'):
                    dtype = {'BOOLEAN': np.bool_, 'FLOAT': np.float32, 'INT': np.int32}[p.type]
                    fields[k] = _block(seq, k, p.array_length if p.is_array else 1, dtype)
            if not fields:
                raise ValueError('unsupported attribute ' + att.data_type)
        out.append([att.name, att.domain, att.data_type, len(seq), fields])
    return sorted(out)


def _weights(obj):
    groups = [[g.name, g.lock_weight] for g in obj.vertex_groups]
    if not groups:
        return [groups, None]
    # RNA has no foreach_get for a sparse collection of deform groups.
    h = hashlib.sha256()
    chunk = bytearray()
    for v in obj.data.vertices:
        if v.groups:
            chunk.extend(struct.pack('<II', v.index, len(v.groups)))
            for g in v.groups:
                if not np.isfinite(g.weight):
                    raise ValueError('non-finite vertex weight')
                chunk.extend(struct.pack('<If', g.group, g.weight))
            if len(chunk) >= 262144:
                h.update(chunk)
                chunk.clear()
    h.update(chunk)
    return [groups, h.hexdigest()]


def _keys(sk, count=None):
    if not sk:
        return None
    rows = [[k.name, k.relative_key.name if k.relative_key else None, k.vertex_group,
             k.interpolation, k.slider_min, k.slider_max, k.mute, k.value, k.frame,
             _block(k.data, 'co', 3, np.float32)] for k in list(sk.key_blocks)[:count]]
    return [_id(sk), sk.use_relative, sk.eval_time, sk.reference_key.name, rows, _custom(sk)]


def _curves(curves):
    out = []
    for f in curves:
        drv = f.driver
        data = None
        if drv:
            data = [drv.type, drv.expression, drv.use_self,
                    [[v.type, v.name, [_props(t) for t in v.targets]] for v in drv.variables]]
        out.append([f.data_path, f.array_index, f.mute, f.extrapolation, data,
                    [_props(m) for m in f.modifiers],
                    [_props(p, ('select_left_handle', 'select_right_handle', 'select_control_point'))
                     for p in f.keyframe_points],
                    _block(f.sampled_points, 'co', 2, np.float32)])
    return out


def _animation(owner, original=None):
    ad = getattr(owner, 'animation_data', None)
    if not ad:
        return None

    def tracks(strips):
        return [[_props(x), _curves(x.fcurves), [_props(m) for m in x.modifiers],
                 tracks(x.strips)] for x in strips]

    curves = list(ad.drivers)
    if original is not None:
        curves = curves[:len(original['drivers'])]
        if not original['animated'] and not curves and not ad.action and not ad.nla_tracks:
            return None
    return [_props(ad), _curves(curves),
            [[t.name, t.mute, t.is_solo, tracks(t.strips)] for t in ad.nla_tracks]]


def _action(action):
    return [[slot.identifier, slot.target_id_type] for slot in action.slots], [
        [layer.name, [[st.type, [[bag.slot_handle, _curves(bag.fcurves)]
                                for bag in st.channelbags]] for st in layer.strips]]
        for layer in action.layers]


def _constraints(owner):
    return [[_props(c), [_props(t) for t in getattr(c, 'targets', ())]] for c in owner.constraints]


def _rig(rig):
    rows = []
    for bone in rig.data.bones:
        pb = rig.pose.bones[bone.name]
        rows.append([bone.name, bone.parent.name if bone.parent else None,
                     _plain(bone.matrix_local), bone.length, _props(bone, ('hide', 'head', 'tail')),
                     _custom(bone), _plain(pb.matrix_basis), pb.rotation_mode, _custom(pb),
                     _constraints(pb)])
    return [_id(rig), _id(rig.data), rig.data.pose_position, _plain(rig.matrix_world),
            _custom(rig), _custom(rig.data), _constraints(rig), rows]


def _modifiers(obj, count=None):
    rows = []
    for m in list(obj.modifiers)[:count]:
        extra = []
        if m.type == 'NODES' and m.node_group:
            for socket in m.node_group.interface.items_tree:
                if socket.item_type == 'SOCKET' and socket.in_out == 'INPUT':
                    item = getattr(m.properties.inputs, socket.identifier, None)
                    if item is not None:
                        extra.append([socket.identifier, _props(item)])
        rows.append([m.type, _props(m), _custom(m), extra])
    return rows


def _tree(tree):
    def socket(s):
        return [s.identifier, s.name, _plain(getattr(s, 'default_value', None))]
    nodes = []
    for n in tree.nodes:
        extra = []
        if hasattr(n, 'color_ramp'):
            extra = [_props(n.color_ramp), [_props(v) for v in n.color_ramp.elements]]
        if hasattr(n, 'mapping') and hasattr(n.mapping, 'curves'):
            extra = [_props(n.mapping), [[_props(p) for p in c.points] for c in n.mapping.curves]]
        nodes.append([n.name, n.bl_idname, _props(n, ('location', 'parent', 'hide', 'color', 'width', 'height',
                       'use_custom_color', 'label')), [socket(s) for s in n.inputs],
                       [socket(s) for s in n.outputs], extra])
    links = [[l.from_node.name, l.from_socket.identifier, l.to_node.name,
              l.to_socket.identifier, l.is_muted] for l in tree.links]
    interface = [[i.item_type, i.name, _props(i)] for i in tree.interface.items_tree]
    return [_id(tree), nodes, links, interface, _animation(tree)]


def _transform(o, skip=()):
    return [_id(o), _id(o.data), _id(o.parent), o.parent_type, o.parent_bone,
            _plain(o.matrix_world), _plain(o.matrix_parent_inverse), _constraints(o),
            o.hide_viewport, o.hide_render, {k: v for k, v in _custom(o).items() if k not in skip}]

def _related(obj, hashes, risks, projection):
    """Include the upstream object/animation graph and immediate consumers.

    Do not descend from a scene/collection into unrelated neighbours. Do not use
    bpy.data global ordering, Python pointers, blend paths or timestamps.
    """
    original_owners, omitted, removed_props, limit = projection
    users = bpy.data.user_map()
    # A modifier's newly appended single-user tree and a new Key datablock
    # never existed in the original graph. Do not drop any other root.
    for new in omitted:
        if new.users != 1 or users.get(new, set()) - {obj, obj.data}:
            raise ValueError('new datablock has unexpected consumers: ' + new.name)
    upstream = {}
    for target, owners in users.items():
        if target in omitted:
            continue
        for owner in owners:
            upstream.setdefault(owner, set()).add(target)
    mesh = obj.data
    roots = {obj, mesh}
    if mesh.shape_keys and mesh.shape_keys not in omitted:
        roots.add(mesh.shape_keys)
    seen = set()
    todo = list(roots)
    while todo:
        x = todo.pop()
        if x in seen:
            continue
        seen.add(x)
        if isinstance(x, (bpy.types.Scene, bpy.types.Collection)):
            risks.add('scene_or_collection_input')
            continue
        todo.extend(upstream.get(x, ()))

    consumers = {x for root in roots for x in users.get(root, ())
                 if x not in seen and isinstance(x, bpy.types.Object)}
    shared, refs, drivers, rigs, mods, mats, deps = [], [], [], [], [], [], []
    for item in sorted(seen | consumers, key=lambda i: tuple(v or '' for v in _id(i))):
        key = _id(item)
        if item.library or item.override_library:
            risks.add('linked_or_override')
        if item in seen:
            real = item.users - int(item.use_fake_user)
            if real > 1 and isinstance(item, (bpy.types.Mesh, bpy.types.Key,
                        bpy.types.Material, bpy.types.NodeTree, bpy.types.Armature,
                        bpy.types.Action, bpy.types.Image)):
                shared.append(key[0] + ':' + key[1])
            relations = sorted([_id(v) for v in users.get(item, ())
                               if v not in omitted and v not in (obj, mesh.shape_keys)
                               and isinstance(v, (bpy.types.Object, bpy.types.Mesh,
                                    bpy.types.Key, bpy.types.Material, bpy.types.NodeTree,
                                    bpy.types.Collection, bpy.types.Armature))], key=str)
            refs.append([key, real, relations])
        ad = _animation(item, original_owners.get(item))
        if ad is not None:
            drivers.append([key, ad])
        if isinstance(item, bpy.types.Object):
            deps.append([_transform(item, removed_props if item == obj else ()),
                         _modifiers(item) if item != obj else None])
            if item.type == 'ARMATURE':
                rigs.append(_rig(item))
            if item.type == 'MESH' and item != obj and item.data != mesh:
                other = item.data
                deps.append([key, _block(other.vertices, 'co', 3, np.float32),
                             _block(other.edges, 'vertices', 2), _block(other.loops, 'vertex_index'),
                             _block(other.polygons, 'loop_start'), _weights(item), _keys(other.shape_keys)])
        elif isinstance(item, bpy.types.Action):
            drivers.append([key, _action(item)])
        elif isinstance(item, bpy.types.Material):
            mats.append([key, _props(item), _custom(item),
                         _tree(item.node_tree) if item.node_tree else None])
        elif isinstance(item, bpy.types.Image):
            packed = [hashlib.sha256(f.packed_file.data).hexdigest() for f in item.packed_files]
            if not packed:
                risks.add('unpacked_image_content_unverified')
            mats.append([key, item.source, item.filepath, item.colorspace_settings.name,
                         item.alpha_mode, packed])
        elif isinstance(item, bpy.types.NodeTree):
            (mods if item.type == 'GEOMETRY' else mats).append(_tree(item))
    hashes['drivers'] = _sha(drivers)
    hashes['armature'] = _sha(rigs)
    hashes['modifiers'] = _sha([_modifiers(obj, limit), mods])
    hashes['materials'] = _sha([[[_id(s.material), s.link] for s in obj.material_slots],
                                _block(mesh.polygons, 'material_index'), mats])
    scene = bpy.context.scene
    hashes['dependencies'] = _sha([deps, refs, _custom(mesh), scene.name, scene.unit_settings.system,
                                   scene.unit_settings.scale_length, scene.frame_subframe,
                                   sorted(s.name for s in obj.users_scene)])
    if mesh.users - int(mesh.use_fake_user) > 1:
        risks.add('shared_mesh')
    if len(obj.users_scene) > 1:
        risks.add('multiple_scenes')
    if not any(s == scene for s in obj.users_scene):
        risks.add('outside_current_scene')
    if consumers:
        risks.add('dependent_objects')
    if any(m.type in {'MULTIRES', 'MESH_CACHE', 'MESH_SEQUENCE_CACHE', 'CLOTH',
                      'FLUID', 'SOFT_BODY', 'DYNAMIC_PAINT', 'PARTICLE_SYSTEM'} for m in
           list(obj.modifiers)[:limit]):
        risks.add('external_or_simulation_data_unverified')
    return sorted(shared), sorted(x.name for x in consumers)


def _inventory(obj):
    def animation(owner):
        ad = getattr(owner, 'animation_data', None)
        return {'animated': bool(ad), 'drivers': [[fc.data_path, fc.array_index]
                for fc in ad.drivers] if ad else []}
    return {'modifiers': [m.name for m in obj.modifiers], 'properties': list(obj.keys()),
            'OBJECT': animation(obj), 'KEY': animation(obj.data.shape_keys)}


def snapshot(obj):
    """Return JSON-compatible, per-domain hashes and readable protection context.

    shared lists referenced data blocks with multiple real users. dependents
    lists direct object consumers. risks are audit signals, not authorizations.
    """
    return _snapshot(obj)


def _snapshot(obj, projection=None):
    try:
        if not isinstance(obj, bpy.types.Object) or obj.type != 'MESH' or obj.is_evaluated:
            raise ValueError('expected an original Blender mesh object')
        mesh = obj.data
        if obj.mode != 'OBJECT' or mesh.is_editmode:
            raise ValueError('object mode required for flushed mesh data')
        if not len(mesh.vertices):
            raise ValueError('empty mesh')
        sk = mesh.shape_keys
        count = None
        if projection is None:
            inventory = _inventory(obj)
            graph = ({}, set(), (), None)
        else:
            count, inventory, graph = projection
            if not count:
                sk = None
        layers = mesh.uv_layers
        active = layers.active.name if layers.active else None
        risks = set()
        if sk and not sk.use_relative:
            risks.add('absolute_shape_keys')
        if obj.use_dynamic_topology_sculpting:
            risks.add('dynamic_topology')
        uv = [[u.name, u.active_render, u.active_clone, _block(u.data, 'uv', 2, np.float32)]
              for u in layers]
        hashes = {
            'topology': _sha([len(mesh.vertices), _block(mesh.edges, 'vertices', 2),
                              _block(mesh.loops, 'vertex_index'), _block(mesh.loops, 'edge_index'),
                              _block(mesh.polygons, 'loop_start'), _block(mesh.polygons, 'loop_total')]),
            'position': _block(mesh.vertices, 'co', 3, np.float32),
            'uv': _sha([active, uv]),
            'attributes': _sha([_attrs(mesh, set(layers.keys())), mesh.has_custom_normals,
                                _block(mesh.polygons, 'use_smooth', dtype=np.bool_)]),
            'weights': _sha(_weights(obj)),
            'shape_keys': _sha(_keys(sk, count)),
        }
        shared, dependents = _related(obj, hashes, risks, graph)
        return dict(schema=_SCHEMA, name=obj.name, mesh=mesh.name, vertices=len(mesh.vertices),
                    edges=len(mesh.edges), faces=len(mesh.polygons), matrix_world=_plain(obj.matrix_world),
                    hashes=hashes, shared=shared, risks=sorted(risks), dependents=dependents,
                    inventory=inventory, shape_key_names=list(sk.key_blocks.keys())[:count] if sk else [],
                    active_uv=active,
                    mesh_users=mesh.users, basis=sk.reference_key.name if sk else None,
                    frame=bpy.context.scene.frame_current, subframe=bpy.context.scene.frame_subframe)
    except (AttributeError, TypeError, RuntimeError, ReferenceError, KeyError, OverflowError) as exc:
        raise ValueError('cannot snapshot mesh: ' + str(exc)) from exc


def _names(seq, label):
    if not isinstance(seq, (list, tuple)) or not all(isinstance(x, str) and x for x in seq):
        raise ValueError(label + ' must be a sequence of names')
    if len(set(seq)) != len(seq):
        raise ValueError('duplicate ' + label)
    return list(seq)


def _append_only(old, now, suffix, label):
    if set(old).intersection(suffix) or now != old + suffix:
        raise ValueError('expected original order and explicit new suffix for ' + label)


def baseline(obj, before, *, added_keys=(), added_modifiers=(), added_drivers=(), added_properties=()):
    """Recompute only the old domains, without mutating Blender or the original snapshot.

    added_keys excludes an automatically created Basis. added_properties names
    object ID properties only. Driver specs are data paths or (owner, path,
    array_index), where owner is 'KEY' or 'OBJECT'. Drivers must address the
    listed additions, in original collection order per owner. Invalid suffixes
    raise ValueError. Always call diff(before, baseline(...)) and separately
    inspect the additions and evaluated results. Added values are not certified.
    """
    try:
        diff(before, before)
        if obj.type != 'MESH' or obj.name != before['name'] or obj.data.name != before['mesh']:
            raise ValueError('target differs from the original')
        old = before['inventory']
        current = _inventory(obj)
        keys = _names(added_keys, 'keys')
        mods = _names(added_modifiers, 'modifiers')
        props = _names(added_properties, 'properties')
        _append_only(old['modifiers'], current['modifiers'], mods, 'modifiers')
        _append_only(old['properties'], current['properties'], props, 'properties')
        sk = obj.data.shape_keys
        names = list(sk.key_blocks.keys()) if sk else []
        original = before['shape_key_names']
        omitted = set()
        if not original and keys:
            if (not sk or not sk.use_relative or not names or sk.reference_key != sk.key_blocks[0]
                    or sk.reference_key.relative_key != sk.reference_key
                    or _block(sk.reference_key.data, 'co', 3, np.float32) != before['hashes']['position']
                    or _custom(sk) or (sk.animation_data and
                    (sk.animation_data.action or sk.animation_data.nla_tracks))):
                raise ValueError('new relative Basis must exactly reproduce the original coordinates')
            omitted.add(sk)
            names = names[1:]
        _append_only(original, names, keys, 'keys')
        for name in mods:
            group = getattr(obj.modifiers[name], 'node_group', None)
            if group:
                omitted.add(group)
        for name in keys:
            if not sk.use_relative or sk.key_blocks[name].relative_key != sk.reference_key:
                raise ValueError('an added key must be relative to the reference key')

        allowed = {'OBJECT': {'["' + bpy.utils.escape_identifier(n) + '"]' for n in props},
                   'KEY': {sk.key_blocks[n].path_from_id('value') for n in keys}}
        modifier_paths = [obj.modifiers[n].path_from_id() for n in mods]
        owners = {'OBJECT': obj, 'KEY': sk}
        suffix = {'OBJECT': [], 'KEY': []}
        if not isinstance(added_drivers, (tuple, list)):
            raise ValueError('added_drivers must be a sequence')
        for spec in added_drivers:
            if isinstance(spec, str):
                matches = [(kind, path, i) for kind in owners
                           for path, i in current[kind]['drivers'] if path == spec]
                if len(matches) != 1:
                    raise ValueError('missing or ambiguous driver path')
                kind, path, i = matches[0]
            elif isinstance(spec, (tuple, list)) and len(spec) == 3:
                kind, path, i = spec
            else:
                raise ValueError('invalid driver declaration')
            if kind not in owners or not isinstance(path, str) or type(i) is not int:
                raise ValueError('invalid driver owner, path or index')
            addresses_new = kind == 'OBJECT' and any(
                path.startswith((prefix + '.', prefix + '[')) for prefix in modifier_paths)
            if path not in allowed[kind] and not addresses_new:
                raise ValueError('driver does not target an explicitly added layer or property')
            if [path, i] in suffix[kind] or [path, i] in old[kind]['drivers']:
                raise ValueError('driver is not a unique addition')
            suffix[kind].append([path, i])
        projection = {}
        for kind, owner in owners.items():
            if current[kind]['drivers'] != old[kind]['drivers'] + suffix[kind]:
                raise ValueError('driver suffix differs for ' + kind)
            if current[kind]['animated'] != old[kind]['animated'] and not suffix[kind]:
                raise ValueError('animation data changed unexpectedly')
            if suffix[kind]:
                projection[owner] = old[kind]
        graph = (projection, omitted, props, len(old['modifiers']))
        inventory = json.loads(json.dumps(old, ensure_ascii=False))
        return _snapshot(obj, (len(original), inventory, graph))
    except (AttributeError, TypeError, RuntimeError, ReferenceError, KeyError, IndexError) as exc:
        raise ValueError('cannot verify additions: ' + str(exc)) from exc


def diff(before, after):
    """Return sorted changed field names. Hash domains use unprefixed names."""
    for snap in (before, after):
        if (not isinstance(snap, dict) or snap.get('schema') != _SCHEMA or
                not isinstance(snap.get('inventory'), dict) or
                not isinstance(snap.get('hashes'), dict) or set(snap['hashes']) != set(_FIELDS) or
                not all(isinstance(v, str) and len(v) == 64 for v in snap['hashes'].values())):
            raise ValueError('incomplete or incompatible mesh snapshot')
    if before.keys() != after.keys():
        raise ValueError('mesh snapshot fields differ')
    changed = [k for k in before if k != 'hashes' and before[k] != after[k]]
    changed.extend(k for k in _FIELDS if before['hashes'][k] != after['hashes'][k])
    return sorted(changed)
