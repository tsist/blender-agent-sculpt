# SPDX-License-Identifier: GPL-3.0-or-later
"""Minimal self-contained 3D viewport capture utilities for sculpt viewport sessions."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _find_v3d():
    import bpy

    wm = bpy.context.window_manager
    if not wm.windows:
        return None, None, None, None
    window = wm.windows[0]
    for area in window.screen.areas:
        if area.type == "VIEW_3D":
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if region is not None:
                return window, area, region, area.spaces.active
    return window, None, None, None


def _capture_rgb(window, region):
    """Grab top-down uint8 HxWx3 RGB array from the exact VIEW_3D WINDOW region."""
    import numpy as np

    w, h = int(region.width), int(region.height)
    x0, y0 = int(region.x), int(region.y)
    buf = window.screenshot(region=((x0, y0), (x0 + w, y0 + h)), use_alpha=False)
    arr = np.frombuffer(buf, dtype=np.uint8)
    expected4 = w * h * 4
    expected3 = w * h * 3
    if arr.size == expected4:
        rgb = arr.reshape(h, w, 4)[:, :, :3]
    elif arr.size == expected3:
        rgb = arr.reshape(h, w, 3)
    else:
        raise RuntimeError(f"Unexpected Window.screenshot buffer size {arr.size} for {w}x{h}")
    return np.ascontiguousarray(rgb[::-1])


def _clean_viewport_chrome(space) -> None:
    """Hide distracting UI panels, gizmos, axes, origins and text overlays."""
    for attr in ("show_region_toolbar", "show_region_ui", "show_region_header",
                 "show_region_asset_shelf", "show_region_asset_shelf_header", "show_gizmo"):
        try:
            setattr(space, attr, False)
        except Exception:
            pass
    ov = space.overlay
    for attr in (
        "show_floor",
        "show_ortho_grid",
        "show_axis_x",
        "show_axis_y",
        "show_axis_z",
        "show_cursor",
        "show_text",
        "show_stats",
        "show_extras",
        "show_bones",
        "show_object_origins",
        "show_object_origins_all",
        "show_relationship_lines",
        "show_outline_selected",
        "show_face_orientation",
        "show_wireframes",
        "show_weight",
        "show_camera_guides",
    ):
        try:
            setattr(ov, attr, False)
        except Exception:
            pass


def save_rgb_png(rgb_top_down: Any, dest: Path) -> dict[str, Any]:
    """Write a top-down uint8 RGB array to PNG atomically using Blender's image writer."""
    import bpy
    import numpy as np

    h, w, _ = rgb_top_down.shape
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
