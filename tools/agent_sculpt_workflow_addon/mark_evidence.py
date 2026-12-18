"""Read actual image bytes and render a separate top-down board echo."""
import math
import os

import bpy
import numpy as np

from .mark_alignment import align


def rgb(item, maximum):
    im = bpy.data.images.load(item["file"], check_existing=False)
    try:
        w, h = im.size
        if not (0 < w <= maximum and 0 < h <= maximum and im.file_format in {"PNG", "JPEG"}):
            raise ValueError("Unsupported or oversized image")
        im.colorspace_settings.name = "Non-Color"
        buf = np.empty(w*h*4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        rgba = buf.reshape(h, w, 4)[::-1]
        if np.min(rgba[:, :, 3]) < .999:
            raise ValueError("Flatten transparency before registration")
        return np.rint(rgba[:, :, :3]*255).clip(0, 255).astype(np.uint8)
    finally:
        bpy.data.images.remove(im)


def register(m, board):
    h, w = board.shape[:2]
    chat = m.get("display")
    kind = m.get("coordinates")
    if kind == "original" and not chat:
        c = [0, 0, w, h]
        a = dict(ok=True, method="bound_original", scale=[1, 1], crop=c)
        error = 1.
        padding = [0]*4
    elif kind == "chat" and chat:
        im = rgb(chat["image"], 4096)
        c = chat["content"]
        a = align(board, im, c, chat.get("crop"))
        padding = [*c[:2], im.shape[1]-c[0]-c[2], im.shape[0]-c[1]-c[3]]
        a.update(content=c, padding_ltrb=padding, chat_wh=list(im.shape[1::-1]))
        if not a["ok"]:
            return a, None
        error = 1. + .5/min(a["scale"])
    else:
        return dict(ok=False, reason="unknown_coordinate_origin"), None
    a.update(content=c, padding_ltrb=padding, uncertainty_px=error,
             formula="original = crop.xy + (display - content.xy) / scale")
    if not ("point" in m or "polygon" in m):
        return a, None
    pts = np.array([m["point"]] if "point" in m else m["polygon"], dtype=float)
    delta = pts - c[:2]
    if not ((delta >= 0).all() and (delta < c[2:]).all()):
        return dict(a, ok=False, reason="outside_content"), None
    p = (delta / a["scale"] + a["crop"][:2]).tolist()
    return a, {"point": p[0]} if "point" in m else {"polygon": p}


def save_rgb_png(rgb_top_down, dest):
    """Write a top-down uint8 RGB array to PNG atomically using Blender's image writer."""

    h, w, _ = rgb_top_down.shape
    # Blender Image pixels are bottom-to-top float32 RGBA
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb_top_down[::-1].astype(np.float32) / 255.0

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.stem}.{os.getpid()}.tmp.png")
    img = bpy.data.images.new("_vp_export", w, h, alpha=False)
    try:
        img.file_format = "PNG"
        img.colorspace_settings.name = "sRGB"
        img.pixels.foreach_set(np.ascontiguousarray(rgba).ravel())
        img.filepath_raw = str(tmp)
        img.save()
    finally:
        bpy.data.images.remove(img)
    os.replace(tmp, dest)
    return {"file": str(dest), "width": int(w), "height": int(h), "bytes": int(dest.stat().st_size)}


def echo(board, mark, error, roles, dest, rect=None):
    canvas = board.copy()
    h, w = canvas.shape[:2]

    def dot(x, y, radius, color, ring=False):
        x, y = round(x), round(y)
        x0, x1 = max(0, x-radius), min(w, x+radius+1)
        y0, y1 = max(0, y-radius), min(h, y+radius+1)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d = (xx-x)**2 + (yy-y)**2
        canvas[y0:y1, x0:x1][(d <= radius**2) & (d >= ((radius-2)**2 if ring else 0))] = color

    def line(points, color):
        for a, b in zip(points, points[1:]+points[:1]):
            if not all(math.isfinite(v) for v in (*a, *b)):
                continue
            first, last = np.clip([a, b], [-w, -h], [2*w, 2*h])
            length = math.ceil(np.linalg.norm(first-last))
            pts = np.rint(np.linspace(first, last, length+1)).astype(int)
            x, y = pts.T
            keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            if rect:
                i, j, rw, rh = rect
                keep &= (x >= i) & (x < i+rw) & (y >= j) & (y < j+rh)
            canvas[y[keep], x[keep]] = color

    if roles:
        for polygon in roles.get("faces", []):
            line(polygon, (0, 255, 226))
        for key, color in (("fixed", (235, 66, 131)), ("falloff", (255, 200, 30)), ("core", (0, 255, 226))):
            for x, y in roles.get(key, []):
                dot(x, y, 2, color)
    if "point" in mark:
        x, y = mark["point"]
        dot(x, y, 13, (30, 30, 30), True)
        dot(x, y, 11, (255, 248, 250), True)
        dot(x, y, max(2, math.ceil(error)), (255, 75, 32), True)
    else:
        line(mark["polygon"], (255, 75, 32))
        for x, y in mark["polygon"]:
            dot(x, y, 3, (255, 248, 250))
    save_rgb_png(canvas, dest)
