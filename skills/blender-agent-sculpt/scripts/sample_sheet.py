"""Read actual surface separation in a disposable Blender opened by blenderctl."""
import bpy, hashlib, json
from pathlib import Path
from mathutils.bvhtree import BVHTree
import numpy as np

def sha(f):
    with Path(f).open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def coords(m):
    points=np.empty(3*len(m.vertices),dtype=np.float32)
    m.vertices.foreach_get('co',points)
    return points.reshape(-1,3)

def world(m,obj):
    A=np.asarray(obj.matrix_world)
    return (coords(m)@A[:3,:3].T+A[:3,3])*1000.

def selected(m,slot):
    return sorted({i for f in m.polygons if f.material_index==slot for i in f.vertices})

if not __debug__:
    raise RuntimeError("Sampling requires enabled checks")
assert bpy.app.build_hash==b'02f0899d78e3'
src=parameters['source']
assert sha(src['file'])==src['expected_sha256']
assert bpy.ops.wm.open_mainfile(filepath=src['file'], load_ui=False, use_scripts=False)=={'FINISHED'}
obj=bpy.data.objects[parameters['object']]
assert obj.type=='MESH' and obj.users==obj.data.users==1 and obj.library is None
assert bpy.context.scene.unit_settings.scale_length==1.
sig=hashlib.sha256(coords(obj.data).tobytes()).hexdigest()
assert sig==parameters['control_sha256']
sub,mask=list(obj.modifiers)
assert sub.type=='SUBSURF' and sub.levels==sub.render_levels==2 and sub.show_viewport
assert mask.name==parameters['mask'] and mask.type=='MASK' and mask.show_viewport
sheet,shell=parameters['sheet'],parameters['shell']
assert sheet!=shell and all(obj.material_slots[int(k)].name==v for k,v in parameters['materials'].items())
ids=selected(obj.data,sheet)
axis=np.array(parameters['axis'],float)
assert axis.shape==(3,) and np.isfinite(axis).all() and np.count_nonzero(axis)==1
assert 0 < parameters['reach_mm'] < float('inf')
axis/=np.linalg.norm(axis)
assert ids==parameters['ids'] and not (set(selected(obj.data,shell))&set(ids))
assert not any(edge for edge in obj.data.edges if (edge.vertices[0] in ids)!=(edge.vertices[1] in ids))
# Subdivision preserves the control-vertex index prefix on this host. Cross-check
# membership and edge chains in the evaluated topology instead of trusting labels.
def sample():
    obj.modifiers[-1].show_viewport=False
    bpy.context.view_layer.update()
    mesh=obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    mesh.calc_loop_triangles()
    V=world(mesh,obj)
    tri=np.empty(len(mesh.loop_triangles)*3,dtype='i4')
    mesh.loop_triangles.foreach_get('vertices',tri)
    tri=tri.reshape(-1,3)
    faces=np.empty(len(mesh.loop_triangles),dtype='i4')
    mesh.loop_triangles.foreach_get('polygon_index',faces)
    material=np.empty(len(mesh.polygons),dtype='i4')
    mesh.polygons.foreach_get('material_index',material)
    slots=material[faces]
    layer=np.unique(tri[slots==sheet])
    assert layer[layer<len(obj.data.vertices)].tolist()==ids
    assert not np.intersect1d(layer,tri[slots!=sheet]).size
    # Each control edge becomes a four-edge chain at subdivision level two.
    hood={int(i):set() for i in layer}
    edges=np.empty(len(mesh.edges)*2,dtype='i4')
    mesh.edges.foreach_get('vertices',edges)
    for i,j in edges.reshape(-1,2):
        if i in hood:
            hood[i].add(int(j))
            hood[j].add(int(i))
    rings={}
    for i in ids:
        near={i}
        for _ in range(4):near|={v for j in near for v in hood[j]}
        rings[i]=near.intersection(ids)
    for edge in obj.data.edges:
        a,b=edge.vertices
        if a in rings:assert b in rings[a]
    bvh=BVHTree.FromPolygons(V,tri[slots==shell],all_triangles=True)
    support={}
    face_depth={}
    for i in layer:
        p=V[i]
        # Cast from the outside toward the support surface. Do not accept the reverse shell.
        hit=bvh.ray_cast(p+axis*parameters['reach_mm'],-axis,parameters['reach_mm']*2)[0]
        other=bvh.ray_cast(p-axis*parameters['reach_mm'],axis,parameters['reach_mm']*2)[0]
        assert hit is not None and other is not None and (other-hit).length < .001, int(i)
        support[int(i)]=float(np.dot(hit,axis))
        face_depth[int(i)]=float(p@axis)
    gaps=np.array([face_depth[i]-support[i] for i in layer])
    assert np.all(np.isfinite(gaps)) and gaps.min()>0
    return dict(ids=ids,support_mm={i:support[i] for i in ids},sheet_mm={i:face_depth[i] for i in ids},
                hit=len(support),gap_mm=np.percentile(gaps,[0,50,100]).round(4).tolist(),
                correspondence='index prefix, material membership and four-edge chain check',
                source=src,control_sha256=sig,object=obj.name,axis=axis.tolist(),
                sheet=sheet,shell=shell,mask=mask.name)
try:
    payload=sample()
finally:
    mask.show_viewport=True
    bpy.context.view_layer.update()
assert mask.show_viewport and sha(src['file'])==src['expected_sha256']
assert hashlib.sha256(coords(obj.data).tobytes()).hexdigest()==sig
with (Path(job_directory)/'output-spacing.json').open('x',encoding='utf8') as stream:
    json.dump(payload,stream,ensure_ascii=False,indent=2)
result=dict(gap_mm=payload['gap_mm'],hit=payload['hit'],unchanged=True)
