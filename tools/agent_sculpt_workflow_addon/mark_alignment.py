"""Register a screenshot against its original board. No mesh or annotation inference.

Rectangles are integer [left, top, width, height] in top-down image pixels.
The caller maps marks from the content origin by the returned scale exactly once.
"""
import numpy as np


def _rect(box, image):
    if not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(v) is not int for v in box):
        return False
    x, y, w, h = box
    return 0 <= x and 0 <= y and 32 <= w <= image.shape[1] - x and 32 <= h <= image.shape[0] - y


def _edges(rgb):
    # Two independent directions. Clip strong strokes so their colour or contrast
    # cannot overpower the original texture in the proposal pass.
    out = []
    for axis in (1, 0):
        a = rgb.swapaxes(0, axis)
        grad = np.abs(a[1:].astype(np.int16) - a[:-1]).max(axis=2)
        out.append(np.maximum(grad - 9, 0).clip(max=48).astype(np.float32).swapaxes(0, axis))
    return out


def _pool(edges, step):
    out = []
    for axis, g in enumerate(edges):
        pads = [(0, 0), (0, 0)]
        pads[1-axis] = (0, 1)
        g = np.pad(g, pads)
        out.append(np.add.reduceat(np.add.reduceat(g, np.arange(0, g.shape[0], step), axis=0),
                                   np.arange(0, g.shape[1], step), axis=1))
    return out


def _peaks(source, target, step):
    """Valid offsets only. FFT correlation proposes translations, never certifies them."""
    score = None
    for a, b in zip(source, target):
        h, w = b.shape
        norm = np.linalg.norm(b)
        if not norm:
            return []
        ab = np.fft.irfft2(np.fft.rfft2(a) * np.fft.rfft2(b, s=a.shape, axes=(0, 1)).conj(),
                           s=a.shape, axes=(0, 1))
        sums = np.pad((a * a).cumsum(0, dtype=float).cumsum(1), ((1, 0), (1, 0)))
        energy = sums[h:, w:] + sums[:-h, :-w] - sums[:-h, w:] - sums[h:, :-w]
        corr = ab[:energy.shape[0], :energy.shape[1]] / (norm * np.sqrt(energy + 1))
        score = corr if score is None else score * corr
    offsets = []
    for _ in range(16):
        y, x = np.unravel_index(score.argmax(), score.shape)
        if score[y, x] < 0.015:
            break
        offsets.append((int(x) * step, int(y) * step))
        score[max(0, y-1):y+2, max(0, x-1):x+2] = 0
    return offsets


def _sample(edges):
    y, x = np.nonzero(edges > 10)
    take = np.linspace(0, len(x)-1, min(384, len(x)), dtype=int)
    return x[take], y[take]


def _scores(original, shot, anchors, wh, offsets, evidence=None):
    """Score on the native pixel grid. Truncated residuals tolerate local ink.

    Each anchor checks both sides of a *directed* transition, including colours.
    Flat areas are checked separately so matching outlines alone do not suffice.
    """
    w, h = wh
    height, width = shot.shape[:2]
    starts = np.array(offsets, dtype=int)
    errors, supports = [], []
    for axis, (x, y) in enumerate(anchors):
        if axis == 0:
            x, y = np.r_[x, x+1], np.tile(y, 2)
        elif axis == 1:
            x, y = np.tile(x, 2), np.r_[y, y+1]
        # Raster resampling uses pixel centres. Mark coordinates use image edges.
        sx = ((x + 0.5) * w / width - 0.5).clip(0, w-1)
        sy = ((y + 0.5) * h / height - 0.5).clip(0, h-1)
        left, top = sx.astype(int), sy.astype(int)
        dx, dy = (sx-left).astype('f')[:, None], (sy-top).astype('f')[:, None]
        expected = shot[y, x].astype('f')
        residuals = []
        for chunk in range(0, len(starts), 96):
            ox, oy = starts[chunk:chunk+96].T[:, :, None]
            lo, hi = ox + left, ox + np.minimum(left+1, w-1)
            up, down = oy + top, oy + np.minimum(top+1, h-1)
            actual = ((1-dy)*((1-dx)*original[up, lo] + dx*original[up, hi]) +
                      dy*((1-dx)*original[down, lo] + dx*original[down, hi]))
            diff = np.abs(actual - expected).max(axis=2)
            if axis != 2:
                diff = diff.reshape(len(ox), 2, -1).mean(1)
                if evidence is not None:
                    # A low RGB residual in a flat field is not an edge match.
                    # Require nearby, same-signed contrast in the original too.
                    a, b = np.split(actual[0], 2)
                    d, e = np.split(expected, 2)
                    match = ((a-b)*(d-e)).max(1) >= 100
                    evidence.append(int(np.count_nonzero(match & (diff[0] <= 18))))
            residuals.append(diff)
        err = np.concatenate(residuals)
        supports.append((err <= (14 if axis == 2 else 18)).mean(1))
        errors.append(np.minimum(err, 36).mean(1))
    cost = errors[0] + errors[1] + errors[2]
    return [(float(cost[i]), [int(x), int(y), w, h], [float(v[i]) for v in supports])
            for i, (x, y) in enumerate(starts)]


def align(original, chat, content, crop=None):
    """Find, or independently verify, a uniform crop/resize. Ambiguity abstains."""
    out = dict(ok=False, reason="", crop=None, scale=None, method="edge-correlation+rgb-pairs-v1")

    def refuse(reason):
        return dict(out, reason=reason)

    if any(not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3
           for a in (original, chat)) or max(original.shape) > 2048 or max(chat.shape) > 4096:
        return refuse("invalid_or_oversized_image")
    if not _rect(content, chat) or (crop is not None and not _rect(crop, original)):
        return refuse("invalid_content_or_crop")
    x, y, cw, ch = content
    shot = chat[y:y+ch, x:x+cw]
    anchors = [_sample(g) for g in _edges(shot)]
    out["edge_samples_xy"] = [len(p[0]) for p in anchors]
    if min(out["edge_samples_xy"]) < 20:
        return refuse("insufficient_texture")
    gx, gy = np.meshgrid(np.linspace(0, cw-1, 24, dtype=int), np.linspace(0, ch-1, 24, dtype=int))
    anchors.append((gx.ravel(), gy.ravel()))
    height, width = original.shape[:2]
    step = 4
    source = _pool(_edges(original), step)
    sizes = set()
    if crop is not None:
        w, h = crop[2:]
        if abs(cw*h - ch*w) > (w+h)*0.5 + 1:
            return refuse("nonuniform_scale")
        sizes.add((w, h))
    for scale in (0.75, 1, 1.5):
        if cw <= width*scale + 0.5 and ch <= height*scale + 0.5:
            sizes.add((min(width, round(cw/scale)), min(height, round(ch/scale))))
        if abs(cw - width*scale) <= 0.5 and abs(ch - height*scale) <= 0.5:
            sizes.add((width, height))
    scores = []
    for w, h in sorted(sizes):
        if min(w, h) < 32 or abs(cw*h - ch*w) > (w+h)*0.5 + 1:
            continue
        scaled = shot[((np.arange(h)+0.5)*ch/h).astype(int)[:, None],
                      ((np.arange(w)+0.5)*cw/w).astype(int)]
        peaks = _peaks(source, _pool(_edges(scaled), step), step)
        offsets = {(i, j) for px, py in peaks
                   for i in range(max(0, px-step), min(width-w, px+step)+1)
                   for j in range(max(0, py-step), min(height-h, py+step)+1)}
        if crop is not None and (w, h) == tuple(crop[2:]):
            offsets.add(tuple(crop[:2]))
        if offsets:
            offsets = sorted(offsets)
            if len(offsets) > 48:
                rough = _scores(original, shot, [(x[::8], y[::8]) for x, y in anchors], (w, h), offsets)
                offsets = [p[:2] for _, p, _ in sorted(rough)[:48]]
            scores.extend(_scores(original, shot, anchors, (w, h), offsets))
    if not scores:
        return refuse("no_matching_crop")
    scores.sort()
    best, box, agreement = scores[0]
    out.update(proposal=box, residual=round(best, 3), agreement_xy_area=[round(v, 4) for v in agreement])
    if min(agreement[:2]) < 0.48 or agreement[2] < 0.88 or best > 42:
        return refuse("texture_disagrees")
    matched = []
    _scores(original, shot, anchors, box[2:], [box[:2]], matched)
    out["matched_edges_xy"] = matched
    if min(matched) < 16:
        return refuse("insufficient_matched_texture")
    for cost, alt, _ in scores[1:]:
        if cost > best + 2.0:
            break
        if max(abs(a-b) for a, b in zip(box, alt)) > 1:
            return dict(out, reason="ambiguous_crop", alternative=alt)
    if crop is not None and list(crop) != box:
        return refuse("declared_crop_disagrees")
    return dict(out, ok=True, reason="verified", crop=box, scale=[cw/box[2], ch/box[3]])
