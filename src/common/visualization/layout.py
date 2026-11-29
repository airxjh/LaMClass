#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Shared figure layouts and visualization output names.

Responsibilities
----------------
- Resolve frame, epoch and video paths consistently.
- Calculate reusable layout geometry for generated figures.
"""

from __future__ import annotations

import re
from pathlib import Path


VISUALIZATION_DIRECTORY = "visualization_export"


def epoch_directory_key(path):
    """Keep full epoch numbers ordered when their names exceed four digits."""
    name = Path(path).name
    match = re.fullmatch(r"epoch_(\d+)", name)
    return (0, int(match.group(1))) if match else (1, name)


def umap_image_name(frame_prefix="umap_epoch_"):
    """Preserve custom prefixes with one stable image name across epochs."""
    stem = Path(str(frame_prefix)).name.removesuffix("epoch_").rstrip("_") or "umap"
    return stem + ".png"


def umap_frame_path(root, epoch, frame_prefix="umap_epoch_", *, create=True):
    """Group matrix images by the same best/epoch folders as other models."""
    tag = str(epoch)
    match = re.fullmatch(r"(?:checkpoint_)?epoch_(\d+)", tag)
    if match:
        tag = match.group(1)
    filename = umap_image_name(frame_prefix)
    if tag == "init":
        folder = "initial"
    else:
        try:
            folder = f"epoch_{int(tag):04d}"
        except ValueError:
            folder = "best"
            if tag not in {"final", "current", "best", "bestStatDict"}:
                label = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag).strip(".") or "final"
                filename = Path(filename).stem + "_" + label + ".png"
    target = Path(root) / folder / filename
    if create:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def umap_video_path(root, output_name, *, create=True):
    """Use videos/ for a basename and honor explicitly supplied output paths."""
    requested = Path(output_name).expanduser()
    target = (Path(root) / "videos" / requested.name
              if requested.parent == Path(".") else requested)
    if create:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _adaptive_key(path, kind):
    parts = list(Path(path).resolve().parts)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] == "best" or re.fullmatch(r"epoch_\d+", parts[index]):
            del parts[index]
            break
    return str(kind) + ":" + str(Path(*parts))


def _header_lines(text):
    """Keep scientific metadata complete while removing separator bars."""
    rows = []
    for line in str(text or "").splitlines():
        line = re.sub(r"^epoch_(\d+)", lambda match: f"Epoch {int(match.group(1))}", line)
        line = re.sub(r"^best(?=\s|$)", "Best model", line)
        fields = line.split(" | ")
        if fields and fields[0].startswith("Logit C"):
            rows.extend("   ".join(fields[index:index + 4])
                        for index in range(0, len(fields), 4))
        else:
            rows.append("   ".join(fields))
    return rows


def _wrap_lines(lines, renderer, font, width):
    """Wrap using real font metrics; long labels may break between characters."""
    wrapped = []
    for line in lines:
        if not line:
            wrapped.append("")
            continue
        current = ""
        for word in re.findall(r"\S+\s*", line):
            candidate = current + word
            if current and renderer.get_text_width_height_descent(candidate.rstrip(), font, False)[0] > width:
                wrapped.append(current.rstrip())
                current = ""
            if renderer.get_text_width_height_descent(word.rstrip(), font, False)[0] > width:
                for char in word:
                    candidate = current + char
                    if current and renderer.get_text_width_height_descent(candidate, font, False)[0] > width:
                        wrapped.append(current.rstrip())
                        current = ""
                    current += char
            else:
                current += word
        wrapped.append(current.rstrip())
    return wrapped


def adaptive_figure(fig, axes, cfg, path, kind, panel_size, *, title="", caption="",
                    header_fontsize=12.0, header_weight="normal", caption_fontsize=12.0,
                    colorbars=()):
    """Measure one figure layout and reuse its physical geometry during replay.

    Only display geometry is changed. The caller supplies the already computed
    image, sequence or landmark matrix and its existing artists/color scales.
    """
    import numpy as np
    from matplotlib.font_manager import FontProperties

    axes = list(axes)
    bars = dict(colorbars)
    styles = cfg.get("style") or {}
    overrides = {group: {key: value for key, value in values.items() if value is not None}
                 for group, values in styles.items() if isinstance(values, dict)}
    overrides = {group: values for group, values in overrides.items() if values}
    header_style = overrides.get("header", {})
    caption_style = overrides.get("caption", {})
    layout_style = overrides.get("layout", {})
    header_fontsize = float(header_style.get("fontsize", header_fontsize))
    header_weight = header_style.get("fontweight", header_weight)
    caption_fontsize = float(caption_style.get("fontsize", caption_fontsize))
    caption_weight = caption_style.get("fontweight", "normal")
    caption = caption_style.get("text", caption)
    dpi = float(fig.dpi)
    cache = cfg.get("_layout_cache")
    key = _adaptive_key(path, kind) + ":" + str(len(axes))
    if overrides:
        key += ":" + repr(overrides)
    geometry = cache.get(key) if isinstance(cache, dict) else None
    for bar in bars.values():
        bar.ax.set_axes_locator(None)
        bar.ax.set_box_aspect(None)
    header_font = FontProperties(size=header_fontsize, weight=header_weight)
    caption_font = FontProperties(size=caption_fontsize, **({"weight": caption_weight} if "fontweight" in caption_style else {}))
    if geometry is None:
        panel_width, panel_height = map(float, panel_size)
        panel_width = float(layout_style.get("panel_width", panel_width))
        panel_height = float(layout_style.get("panel_height", panel_height))
        insets = np.tile([0.24, 0.10, 0.30, 0.32], (len(axes), 1))
        bar_width = float(layout_style.get("colorbar_width", .13))
        bar_gap = float(layout_style.get("colorbar_gap", .10))
        panel_gap = float(layout_style.get("panel_gap", .28))
        outer = float(layout_style.get("outer_margin", .14))
        bar_right = {index: 0.50 for index in bars}
        header_height, caption_height = 0.0, 0.0
        original_titles = [ax.get_title() for ax in axes]
        reserve = cfg.get("_layout_header_reserve", "") if kind != "heatmap" else ""
        for _ in range(4):
            previous_bar_right = dict(bar_right)
            columns = [panel_width + left + right +
                       (bar_gap + bar_width + bar_right[index] if index in bars else 0)
                       for index, (left, right, _, _) in enumerate(insets)]
            width = sum(columns) + panel_gap * (len(axes) - 1) + 2 * outer
            renderer = fig.canvas.get_renderer()
            for source in (title, reserve):
                if not source:
                    continue
                rows = _wrap_lines(_header_lines(source), renderer, header_font,
                                   max(1.0, (width - 2 * outer) * dpi))
                probe = fig.text(0, 0, "\n".join(rows), fontproperties=header_font,
                                 va="top", linespacing=1.16)
                header_height = max(header_height, probe.get_window_extent(renderer).height / dpi + 0.04)
                probe.remove()
            if caption:
                rows = _wrap_lines(str(caption).splitlines(), renderer, caption_font,
                                   max(1.0, (width - 2 * outer) * dpi))
                probe = fig.text(0, 0, "\n".join(rows), fontproperties=caption_font,
                                 va="top", linespacing=1.12)
                caption_height = max(caption_height, probe.get_window_extent(renderer).height / dpi + 0.03)
                probe.remove()
            axis_y = outer + max(insets[:, 2])
            height = axis_y + panel_height + max(insets[:, 3]) + outer
            if header_height:
                height += header_height + 0.16
            if caption_height:
                height += caption_height + 0.12
            pixel_width = max(2, int(np.ceil(width * dpi / 2)) * 2)
            pixel_height = max(2, int(np.ceil(height * dpi / 2)) * 2)
            width = float(np.nextafter(pixel_width / dpi, np.inf))
            height = float(np.nextafter(pixel_height / dpi, np.inf))
            fig.set_size_inches(width, height, forward=True)
            positions, bar_positions = [], {}
            x = outer
            for index, ax in enumerate(axes):
                left, right, _, _ = insets[index]
                x += left
                position = (x / width, axis_y / height, panel_width / width, panel_height / height)
                ax.set_position(position)
                positions.append(position)
                if index in bars:
                    bar_x = x + panel_width + right + bar_gap
                    bar_position = (bar_x / width, axis_y / height, bar_width / width, panel_height / height)
                    bars[index].ax.set_position(bar_position)
                    bar_positions[index] = bar_position
                x += panel_width + right
                if index in bars:
                    x += bar_gap + bar_width + bar_right[index]
                x += panel_gap
                title_font = ax.title.get_fontproperties()
                ax.set_title("\n".join(_wrap_lines(original_titles[index].splitlines(),
                                                  fig.canvas.get_renderer(), title_font,
                                                  max(1.0, panel_width * dpi))))
                for option, value in overrides.get("subplot", {}).items():
                    if option in {"fontsize", "fontweight", "color"}:
                        ax.title.set(**{option: value})
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            required = insets.copy()
            for index, ax in enumerate(axes):
                box, tight = ax.get_window_extent(renderer), ax.get_tightbbox(renderer)
                if tight is not None:
                    required[index] = np.maximum(required[index], np.array([
                        box.x0 - tight.x0, tight.x1 - box.x1,
                        box.y0 - tight.y0, tight.y1 - box.y1,
                    ]) / dpi + 0.05)
                if index in bars:
                    bar = bars[index]
                    box, tight = bar.ax.get_window_extent(renderer), bar.ax.get_tightbbox(renderer)
                    if tight is not None:
                        bar_right[index] = max(bar_right[index], (tight.x1 - box.x1) / dpi + 0.08)
                        required[index, 3] = max(required[index, 3], (tight.y1 - box.y1) / dpi + 0.05)
                        required[index, 2] = max(required[index, 2], (box.y0 - tight.y0) / dpi + 0.05)
            if (np.all(required <= insets + 1e-8)
                    and all(bar_right[index] <= previous_bar_right[index] + 1e-8 for index in bars)):
                break
            insets = required
        geometry = {"figsize": (width, height), "positions": positions,
                    "bar_positions": bar_positions, "header_height": header_height,
                    "caption_height": caption_height, "outer": outer,
                    "pixel_size": (pixel_width, pixel_height),
                    "header_fontsize": float(header_fontsize),
                    "header_weight": str(header_weight), "caption_fontsize": float(caption_fontsize)}
        if isinstance(cache, dict):
            cache[key] = geometry
    width, height = geometry["figsize"]
    fig.set_size_inches(width, height, forward=True)
    for ax, position in zip(axes, geometry["positions"]):
        ax.set_position(position)
    for index, bar in bars.items():
        if index in geometry["bar_positions"]:
            bar.ax.set_position(geometry["bar_positions"][index])
    fig.canvas.draw()
    # Re-anchor a spatial colorbar to the displayed image rectangle when imshow
    # reduces the axes to preserve a very wide/tall input's true aspect ratio.
    for index, bar in bars.items():
        position = list(geometry["bar_positions"][index])
        actual = axes[index].get_position()
        position[1], position[3] = actual.y0, actual.height
        bar.ax.set_position(position)
    top = 1 - geometry["outer"] / height
    renderer = fig.canvas.get_renderer()
    for text, band_height, fontsize, weight, is_header in (
        (title, geometry["header_height"], geometry["header_fontsize"], geometry["header_weight"], True),
        (caption, geometry["caption_height"], geometry["caption_fontsize"], caption_weight, False),
    ):
        if not text or band_height <= 0:
            continue
        # Future metadata must stay inside the frozen header, even when an
        # external caller supplied no conservative reservation for that stream.
        for _ in range(12):
            font = FontProperties(size=fontsize, weight=weight)
            source = _header_lines(text) if is_header else str(text).splitlines()
            rows = _wrap_lines(source, renderer, font, (width - 2 * geometry["outer"]) * dpi)
            align = header_style.get("align", "center") if is_header else "center"
            x = geometry["outer"] / width if align == "left" else 1 - geometry["outer"] / width if align == "right" else .5
            extra = {key: value for key, value in (header_style if is_header else caption_style).items() if key == "color"}
            artist = fig.text(x, top, "\n".join(rows), ha=align, va="top",
                              fontproperties=font, linespacing=1.16 if is_header else 1.12, **extra)
            measured = artist.get_window_extent(renderer).height / dpi
            if measured <= band_height + 1e-6:
                break
            artist.remove()
            fontsize *= min(0.95, band_height / max(measured, 1e-6) * 0.97)
        top -= (band_height + (0.12 if text == title and caption else 0.16)) / height
    return geometry
