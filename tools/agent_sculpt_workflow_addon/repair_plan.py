"""Classify only locally evidenced triangle patches, never infer intent from shape alone."""
from math import isfinite
import numpy as np

from .repair_scan import Scan, block, digest, guard, proximity, require
from .selection import _components


def _spec(spec, allowed, n):
    keys = {"kind", "max_span_mm", "evidence", "faces", "signature"}
    require(isinstance(spec, dict) and set(spec) <= keys, "invalid fields")
    kind = spec.get("kind")
    require(kind in ("seam", "bridge", "hole"), "unsupported repair kind")
    span = spec.get("max_span_mm")
    require(type(span) in (int, float) and 1.e-6 <= span <= 10000 and isfinite(span), "invalid span")
    evidence = spec.get("evidence")
    require(isinstance(evidence, str) and evidence.strip() and len(evidence) <= 2048 and
            "\0" not in evidence, "explicit evidence of intent is required")
    require(("faces" in spec) == (kind == "bridge"), "face pair required only for bridge")
    if isinstance(allowed, dict):
        allowed = allowed.get("allowed")
    require(isinstance(allowed, list) and 0 < len(allowed) <= 250000 and
            all(type(x) is int and 0 <= x < n for x in allowed) and len(set(allowed)) == len(allowed),
            "explicit unique local vertex domain required")
    mask = np.zeros(n, bool)
    mask[allowed] = True
    return mask


def _oriented(s, indices):
    return [(int(i // 3), int(i % 3), int(s.t[i//3, i%3]),
             int(s.t[i//3, (i+1)%3]), int(s.ei[i//3, i%3])) for i in indices]


def _rim(s, allowed):
    f, j = np.divmod(s.boundary, 3)
    starts = s.t[f,j]
    ends = s.t[f,(j+1)%3]
    local = allowed[starts] & allowed[ends]
    require(int(local.sum()) in (3,6), "need one isolated triangle loop or one/two T seams")
    ids = np.unique(s.w[np.r_[starts[local], ends[local]]])
    require(not np.any((np.isin(s.w[starts], ids) | np.isin(s.w[ends], ids)) & ~local),
            "boundary continues outside allowance")
    return _oriented(s, s.boundary[local])


def _witness(s, faces):
    require(len(set(s.mat[faces].tolist())) == 1 and len(set(s.smooth[faces].tolist())) == 1,
            "inconsistent material or shading witnesses")
    return int(s.mat[faces[0]]), bool(s.smooth[faces[0]])


def _uv_area(p):
    a, b = p[1].astype(float)-p[0], p[2].astype(float)-p[0]
    return a[0]*b[1]-a[1]*b[0]


def _open_fan(s, ids, start, end):
    """The two rim edges must bound a single path through every incident face."""
    f, c = np.divmod(ids, 3)
    a, b = s.ei[f,(c-1)%3], s.ei[f,c]
    links = dict(zip(a.tolist(),b.tolist()))
    require(len(links) == len(set(b.tolist())) == len(ids) and len(ids) >= 2,
            "ambiguous fan incidence at hole")
    spokes = np.unique(np.r_[a,b])
    require(spokes[s.incidence[spokes] == 1].tolist() == sorted([start,end]) and
            (s.incidence[spokes] <= 2).all(), "split fan boundary at hole")
    cursor = start
    while cursor in links:
        cursor = links.pop(cursor)
    # A closed secondary fan passes boundary counts but leaves unused links.
    require(cursor == end and not links, "disconnected fan at hole")
    return spokes


def _hole_normals(s, verts, fans, corners, neighbors, smooth):
    """Require one trustworthy custom corner direction per endpoint."""
    require(smooth and "custom_normal" in s.buffers, "smooth custom-normal witnesses required")
    require(sum(map(len, corners)) <= 512, "excessive fan at hole")
    # Blender's custom normals are in mesh space, even with a mirrored transform.
    local = s.p[verts].astype(float)
    normal = np.cross(local[1]-local[0], local[2]-local[0])
    normal /= np.linalg.norm(normal)
    tri = s.p[s.t[neighbors]].astype(float)
    direction = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    lengths = np.linalg.norm(direction, axis=1)
    require((lengths > 0).all() and ((direction @ normal) > .966 * lengths).all(),
            "steep or folded custom-normal fan")
    witnesses = []
    for ids, spokes in zip(corners, fans):
        for key in ("sharp_edge","uv_seam"):
            require(key not in s.buffers or not s.buffers[key][spokes].any(),
                    "sharp edge or seam at custom-normal hole")
        packed = s.buffers["custom_normal"][ids]
        n = s.normals[ids].astype(float)
        require((packed == packed[0]).all() and (np.linalg.norm(n-n[0],axis=1) <= 1.e-6).all()
                and abs(np.linalg.norm(n[0])-1.) < 1.e-5 and n[0] @ normal > .966,
                "ambiguous or divergent custom-normal witnesses")
        witnesses.append(dict(loops=ids.tolist(), normal=n[0].tolist()))
    return witnesses


def _hole(s, rim):
    require(len(rim) == 3, "need one raw triangular opening")
    chain = {b:(a,e) for _,_,a,b,e in rim}
    require(len(chain) == 3 and set(chain) == {v for _,_,v,_,_ in rim},
            "open path or split chart is not an isolated hole")
    v = min(chain)
    verts, edges = [], []
    for _ in range(3):
        verts.append(v)
        v,e = chain[v]
        edges.append(e)
    require(v == verts[0] and len(set(verts)) == 3, "invalid hole winding")
    require(np.isin(s.w, s.w[verts]).sum() == 3, "coincident parts at hole")
    p = s.coords(verts)
    area = np.cross(p[1]-p[0], p[2]-p[0])
    length = np.linalg.norm(area)
    span2 = np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1).max() ** 2
    require(length > max(1.e-14, .05 * span2), "near-degenerate loop or T seam")
    faces = [f for f,*_ in rim]
    require(len(set(faces)) == 3 and (s.normals_at(faces) @ (area/length) > .75).all(),
            "opening has incompatible orientation or curvature")
    corners = [np.flatnonzero(s.t.ravel() == x) for x in verts]
    fans = [_open_fan(s, ids, edges[i], edges[i-1]) for i,ids in enumerate(corners)]
    neighbors = np.unique(np.concatenate(corners) // 3)
    material, smooth = _witness(s, neighbors)
    uv = {}
    for name in s.uv:
        a = s.buffers[name]
        require(all(np.all(a[ids] == a[ids[0]]) for ids in corners), "UV chart is ambiguous at hole")
        points = np.stack([a[ids[0]] for ids in corners])
        signed = _uv_area(points)
        require(abs(signed) > 1.e-15 and all(_uv_area(a[3*f:3*f+3])*signed > 0 for f in faces),
                "folded or degenerate UV chart")
        uv[name] = points.tolist()
    fill = dict(new_face=s.nf, vertices=verts, edges=edges, uv=uv, material=material,
                smooth=smooth, witness_faces=faces)
    if s.mesh.has_custom_normals:
        fill["normal_witnesses"] = _hole_normals(s, verts, fans, corners, neighbors, smooth)
    return fill


def _seams(s, rim, allowed):
    require(s.uv, "cannot establish chart separation without UV evidence")
    candidates = []
    for i, (f,j,a,b,e) in enumerate(rim):
        for k, (g,q,c,m,_) in enumerate(rim):
            if s.w[b] != s.w[c] or b == c:
                continue
            for l, (h,r,n,d,_) in enumerate(rim):
                if (m != n or s.w[a] != s.w[d] or a == d or
                        len({f,g,h}) != 3 or len({s.w[a],s.w[b],s.w[m]}) != 3):
                    continue
                x, y, z = s.coords([a,b,m])
                delta = y - x
                length = float(np.linalg.norm(delta))
                if length <= 1.e-9:
                    continue
                t = float((z-x) @ delta / (length * length))
                gap = float(np.linalg.norm(x + t*delta - z))
                if not (.05 <= t <= .95 and gap <= min(.00015, .0002*length)):
                    continue
                opposite = int(s.t[f, (j+2)%3])
                require(allowed[opposite], "opposite vertex outside allowed region")
                material, smooth = _witness(s, [f,g,h])
                normals = s.normals_at([f,g,h])
                require((normals @ normals.T > .5).all(), "unrelated or folded seam surfaces")
                u, v = 3*f+j, 3*f+(j+1)%3
                uv = {}
                separate = False
                for name in s.uv:
                    data = s.buffers[name]
                    separate |= bool((data[u] != data[3*h+(r+1)%3]).any() or
                                     (data[v] != data[3*g+q]).any())
                    require(np.array_equal(data[3*g+(q+1)%3], data[3*h+r]),
                            "opposite side has conflicting UV witnesses")
                    uv[name] = ((1-t)*data[u].astype(float) + t*data[v]).astype('f').tolist()
                require(separate, "no defensible split-UV seam")
                patch = dict(parent=f, from_vertex=a, to_vertex=b, coincident=m, opposite=opposite,
                             old_edge=e, loop=v, fraction=t, gap_mm=gap, uv=uv,
                             material=material, smooth=smooth, witness_faces=[g,h])
                candidates.append(({i,k,l},patch))
    require(len(candidates)*3 == len(rim) and len(set.union(*(x[0] for x in candidates))) == len(rim),
            "seam pairing absent or ambiguous")
    patches = sorted((x[1] for x in candidates), key=lambda a:a["parent"])
    require(len({p["parent"] for p in patches}) == len(patches), "more than one split per triangle")
    for i, patch in enumerate(patches):
        patch.update(new_vertex=s.n+i, new_face=s.nf+i, new_edges=[s.ne+2*i,s.ne+2*i+1])
    return patches


def _bridge(s, pair, allowed):
    require(isinstance(pair, list) and len(pair) == 2 and
            all(type(i) is int and 0 <= i < s.nf for i in pair) and pair[0] != pair[1],
            "two distinct in-range bridge face indices required")
    require(not s.mesh.has_custom_normals, "bridge with split normals needs manual fan review")
    verts = np.unique(s.t[pair])
    require(len(verts) == 4 and allowed[verts].all(), "bridge is not a local two-triangle strip")
    require(np.isin(s.w, s.w[verts]).sum() == 4, "ambiguous coincident vertices at bridge")
    edges, occurrence = np.unique(s.ei[pair], return_counts=True)
    middle = edges[occurrence == 2]
    banks = edges[(occurrence == 1) & (s.incidence[edges] == 2)]
    sides = edges[(occurrence == 1) & (s.incidence[edges] == 1)]
    require(len(middle) == 1 and s.incidence[middle[0]] == 2 and len(banks) == len(sides) == 2
            and len(np.unique(s.e[banks])) == 4, "not a strip between two disjoint bank edges")
    removed = np.sort(np.r_[middle,sides])
    adjacent = np.flatnonzero(np.isin(s.ei, banks).any(axis=1))
    _witness(s, adjacent)
    require((s.normals_at(pair)[0] @ s.normals_at(pair)[1]) > .75, "folded bridge")
    roots = _components(s.n, s.w[np.delete(s.e, removed, axis=0)])
    require(roots[s.w[s.e[banks[0],0]]] != roots[s.w[s.e[banks[1],0]]],
            "another path connects both banks; not a proven isolated bridge")
    return dict(vertices=verts.tolist(), removed_faces=sorted(pair), removed_edges=removed.tolist(),
                bank_edges=banks.tolist(), bank_vertices=s.e[banks].tolist())


def prepare(obj, spec, allowed):
    guard(obj)
    mask = _spec(spec, allowed, len(obj.data.vertices))
    s = Scan(obj)
    kind = spec["kind"]
    require(not s.state["collapsed_edges"] and not s.state["loose_edges"], "collapsed or loose edges")
    if kind == "bridge":
        details = _bridge(s, spec["faces"], mask)
        vertices = details["vertices"]
        patches = s.t[details["removed_faces"]].tolist()
        uncertainty = "original bank contours before the bridge are unknown; both banks remain open"
    else:
        rim = _rim(s, mask)
        vertices = sorted({x for _,_,a,b,_ in rim for x in (a,b)})
        if kind == "hole":
            details = _hole(s, rim)
            patches = [details["vertices"]]
            uncertainty = "planar triangle from neighboring chart only; original hidden relief is unknown"
        else:
            splits = _seams(s, rim, mask)
            details = dict(splits=splits)
            vertices = sorted(set(vertices) | {q["opposite"] for q in splits})
            patches = [[q["from_vertex"],q["coincident"],q["opposite"]] for q in splits]
            patches += [[q["coincident"],q["to_vertex"],q["opposite"]] for q in splits]
            uncertainty = "long chart resampled at observed short-edge junction; UV islands remain separate"
    near_defect = np.r_[s.multi, s.wrong]
    require(not np.isin(s.w[vertices], np.r_[near_defect // s.n, near_defect % s.n]).any(),
            "nearby non-manifold or winding defect")
    points = s.coords(vertices)
    span = float(np.linalg.norm(points[:,None]-points, axis=2).max())
    require(0 < span <= spec["max_span_mm"], "patch exceeds permitted span")
    clearance = min(.025, span * .015)
    check = proximity(s, patches, clearance, replaced=[x["parent"] for x in details.get("splits", [])],
                      current=details.get("removed_faces", []))
    changes = dict(kind=kind, **details)
    rec = dict(version=1, kind=kind, before=s.state, changes=changes,
               boundary=dict(vertices=vertices, span_mm=span, allowance_sha256=block(np.flatnonzero(mask)),
                             allowed_count=int(mask.sum())), proximity=check,
               request={k:v for k,v in spec.items() if k != "signature"},
               uncertainties=[uncertainty, "repair intent is caller-declared; hidden detail is not inferred"])
    rec["signature"] = digest(rec)
    if "signature" in spec:
        require(spec["signature"] == rec["signature"], "stale plan signature")
    return s, rec
