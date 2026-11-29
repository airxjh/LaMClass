#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Adapted UMAP visualization for matrix models.

Responsibilities
----------------
- Prepare projections, predictions and landmark trajectories.
- Draw styled figures and manage frame storage and video export.
"""

from common.cli_help import t as _project_message
from common.cli_help import language as get_language, set_language as set_ui_language, t as _translate, register_messages, input_aliases, format_exception
import os
import contextlib
import shutil
import subprocess
import tempfile
import atexit
from pathlib import Path
from common.cli_help import display_path
from common.visualization.layout import umap_frame_path, umap_video_path
import time
from typing import Any, Dict, Optional, List
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.gridspec import GridSpec


# ==========================
# Shared constants
# ==========================

TRANS_MAP: Dict[str, Any] = {}

DEFAULT_VISUAL_CONFIG: Dict[str, Any] = {
    "sample_point_size": 1.3,
    "landmark_point_size": 10.0,
    "wrong_point_size": 1.3,

    "sample_alpha": 0.50,
    "landmark_alpha": 1.00,
    "wrong_alpha": 0.70,

    "sample_marker": "o",
    "landmark_marker": "1",
    "wrong_marker": "x",
    "landmark_linewidth": 1.0,

    # Landmark trajectory recording and rendering.
    "show_landmark_trajectory": False,
    "landmark_trajectory_interval": 1,
    "landmark_trajectory_window": 1,
    "landmark_trajectory_alpha": 0.35,
    "landmark_trajectory_linewidth": 1.2,
    "landmark_trajectory_fade_out": None,
    "landmark_trajectory_fade_basis": "epoch",
    "landmark_trajectory_fade_rule": "older_than",
    "landmark_trajectory_fade_time_unit": "seconds",
    "landmark_trajectory_fade_alpha_scale": 0.25,
    "landmark_trajectory_global_fade": False,
    "landmark_trajectory_global_fade_frames": 50,
    "landmark_trajectory_rolling_fade": False,
    "landmark_trajectory_rolling_frames": 10,

    "draw_wrong_as_text": True,
    "wrong_font_scale": 2.50,
    "wrong_point_color": "black",

    "initial_sample_color": "black",
    "initial_sample_alpha": 0.50,

    "class_colors": None,
    "landmark_colors": None,
    "sample_color_palette": "tab20",
    "landmark_color_palette": "tab20b",

    "figsize": [14, 10],
    "dpi": 300,
    "show_title": True,
    "show_axes": True,
    "show_axes_ticks": True,
    "show_grid": False,
    "background_color": "white",

    "show_class_legend": True,
    "show_landmark_legend": True,
    "legend_fontsize": 10,
    "legend_marker_size": 9,
    "max_legend_classes": 5,

    "fps": 20,
    "video_name": "umap_training.mp4",
    "frame_prefix": "umap_epoch_",
    "ffmpeg_path": "ffmpeg",
    "ffmpeg_crf": 18,
    "ffmpeg_preset": "medium",

    "use_linux_tmp_frames": False,
    "tmp_flush_free_ratio": 0.15,
    "tmp_flush_min_free_gb": 1.0,
    "tmp_flush_every_n_frames": 20,
}

TAB_SAMPLE_COLOR_CANDIDATES = [
    ("#1F77B4", "sample_blue"), ("#FF7F0E", "sample_orange"),
    ("#2CA02C", "sample_green"), ("#8C564B", "sample_brown"),
    ("#393B79", "sample_indigo"), ("#7F7F7F", "sample_gray"),
    ("#BCBD22", "sample_olive"), ("#9467BD", "sample_purple"),
    ("#637939", "sample_moss"), ("#8C6D31", "sample_mustard"),
    ("#843C39", "sample_brick"), ("#17BECF", "sample_cyan"),
    ("#7B4173", "sample_plum"), ("#5254A3", "sample_blue_purple"),
    ("#6B6ECF", "sample_periwinkle"), ("#8CA252", "sample_olive_green"),
    ("#BD9E39", "sample_gold_brown"), ("#A55194", "sample_magenta_dark"),
    ("#D62728", "sample_red"), ("#6B6B6B", "sample_dark_gray"),
]

TAB_LANDMARK_COLOR_CANDIDATES = [
    ("#E41A1C", "landmark_bright_red"), ("#00BFC4", "landmark_bright_cyan"),
    ("#F0E442", "landmark_bright_yellow"), ("#F781BF", "landmark_bright_pink"),
    ("#C7C7C7", "landmark_light_gray"), ("#56B4E9", "landmark_sky_blue"),
    ("#FDB462", "landmark_apricot"), ("#FB8072", "landmark_coral"),
    ("#CAB2D6", "landmark_light_lavender"), ("#4DAF4A", "landmark_bright_green"),
    ("#B3DE69", "landmark_bright_yellowgreen"), ("#9EDAE5", "landmark_light_cyan"),
    ("#F7B6D2", "landmark_light_pink"), ("#DBDB8D", "landmark_light_olive_yellow"),
    ("#AEC7E8", "landmark_light_blue"), ("#FFBB78", "landmark_light_orange"),
    ("#98DF8A", "landmark_light_green"), ("#C49C94", "landmark_rose_brown"),
    ("#C5B0D5", "landmark_light_purple"), ("#E7BA52", "landmark_gold"),
]

TAB_SAMPLE_COLORS = [c for c, _family in TAB_SAMPLE_COLOR_CANDIDATES]

TAB_LANDMARK_COLORS = [c for c, _family in TAB_LANDMARK_COLOR_CANDIDATES]

ACADEMIC_SAMPLE_COLORS = TAB_SAMPLE_COLORS

ACADEMIC_LANDMARK_COLORS = TAB_LANDMARK_COLORS

_TEXT_COLOR = "#243247"

_MUTED_COLOR = "#5D6B7C"

_BORDER_COLOR = "#CBD3DD"

_GRID_COLOR = "#E6EBF1"

# ==========================
# Projection, inference and video helpers
# ==========================

def set_umap_language(lang=None, trans_map=None):
    global TRANS_MAP
    set_ui_language(lang)
    if trans_map is not None:
        TRANS_MAP = dict(trans_map)
        register_messages(TRANS_MAP)

def _t(key: str, fallback: str | None = None) -> str:
    return _translate(key)

def _merge_config(visual_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    cfg = dict(DEFAULT_VISUAL_CONFIG)
    if visual_config:
        cfg.update(visual_config)

    if isinstance(cfg.get("figsize"), list):
        cfg["figsize"] = tuple(cfg["figsize"])
    elif isinstance(cfg.get("figsize"), tuple):
        pass
    else:
        cfg["figsize"] = tuple(DEFAULT_VISUAL_CONFIG["figsize"])

    return cfg

def _safe_int_key_dict(d: Optional[Dict[Any, Any]]) -> Dict[int, Any]:
    if not d:
        return {}

    out = {}
    for k, v in d.items():
        try:
            out[int(k)] = v
        except Exception:
            continue

    return out

def _normalize_class_names(class_names: Optional[Dict[Any, Any]], num_classes: int,) -> Dict[int, str]:
    if class_names is None:
        return {i: f"Class {i}" for i in range(num_classes)}

    fixed = {}
    for k, v in class_names.items():
        try:
            index = int(k)
            name = str(v)
            fixed[index] = name if name.strip() and name.isascii() else f"Class {index}"
        except Exception:
            continue

    for i in range(num_classes):
        fixed.setdefault(i, f"Class {i}")

    return fixed

def _as_float_or_none(value):
    """Parse optional numeric configuration values and None-like strings."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in {"", "none", "null", "off", "false"}:
            return None
        try:
            return float(text)
        except Exception:
            return None
    try:
        return float(value)
    except Exception:
        return None

def _as_epoch_number(value):
    """Convert numeric epoch labels and names such as ``epoch_012``."""
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        pass
    import re
    matches = re.findall(r"-?\d+(?:\.\d+)?", str(value))
    if not matches:
        return None
    try:
        return float(matches[-1])
    except Exception:
        return None

def _normalize_fade_basis(value):
    text = str(value or "epoch").strip().lower()
    if text in {"frame", "frames"}:
        return "frame"
    return "time" if text in {"time", "timestamp", "clock", "wall_time", "wall-time"} else "epoch"

def _normalize_fade_rule(value):
    text = str(value or "older_than").strip().lower().replace("-", "_")
    if text == "linear":
        return "linear"
    if text in input_aliases('input_umap_rendering_absolute_absolute_before_before_cutoff_front_thres'):
        return "before"
    if text in input_aliases('input_umap_rendering_absolute_after_after_back_behind'):
        return "after"
    return "older_than"

def _normalize_time_unit(value):
    text = str(value or "seconds").strip().lower()
    return "minutes" if text in {"minute", "minutes", "min", "mins", "m"} else "seconds"

def _is_tab_like_palette(palette: Any) -> bool:
    key = str(palette or "").strip().lower()
    return key in {
        "",
        "tab",
        "tab10",
        "tab20",
        "tab20b",
        "tab20c",
        "academic",
        "academic_landmark",
        "landmark_academic",
        "okabe_ito",
        "okabe-ito",
        "colorblind",
        "okabe_ito_landmark",
        "okabe-ito-landmark",
    }

def _candidate_colors_for_palette(palette: Any, role: str):
    key = str(palette or "").strip().lower()

    if _is_tab_like_palette(key):
        return TAB_LANDMARK_COLOR_CANDIDATES if role == "landmark" else TAB_SAMPLE_COLOR_CANDIDATES

    try:
        cmap = plt.colormaps[palette]
    except Exception:
        cmap = plt.colormaps["tab20"]

    # Non-tab palettes do not have reliable semantic families, so use synthetic
    # per-index color families.
    return [(cmap(i / 19), f"{key}_{i}") for i in range(20)]

def _pick_colors_without_used_families(candidates, count: int, used_families: set, used_colors: set):
    picked = []
    picked_families = set()

    # First pass: avoid any family already used by the other role, avoid repeated
    # families within the current role, and avoid exact color reuse.
    for color, family in candidates:
        color_key = str(color).lower()
        if family in used_families or family in picked_families or color_key in used_colors:
            continue
        picked.append((color, family))
        picked_families.add(family)
        used_colors.add(color_key)
        if len(picked) >= count:
            return picked

    # Second pass: if many classes exhaust distinct tab families, still avoid exact
    # color duplicates and avoid repeated families within the current role first.
    for color, family in candidates:
        color_key = str(color).lower()
        if family in picked_families or color_key in used_colors:
            continue
        picked.append((color, family))
        picked_families.add(family)
        used_colors.add(color_key)
        if len(picked) >= count:
            return picked

    # Final fallback for very large class counts: repeat only after all candidates
    # have been used. The default visual config should still warn above 20 classes.
    i = 0
    while len(picked) < count and candidates:
        color, family = candidates[i % len(candidates)]
        picked.append((color, family))
        i += 1

    return picked

def _resolve_sample_landmark_color_lists(
    class_color_map: Optional[Dict[Any, Any]],
    landmark_color_map: Optional[Dict[Any, Any]],
    num_classes: int,
    sample_palette: str,
    landmark_palette: str,
) -> tuple[List[Any], List[Any]]:
    class_user_colors = _safe_int_key_dict(class_color_map)
    landmark_user_colors = _safe_int_key_dict(landmark_color_map)

    sample_candidates = _candidate_colors_for_palette(sample_palette, "sample")
    landmark_candidates = _candidate_colors_for_palette(landmark_palette, "landmark")

    # Resolve sample colors first, then choose landmark colors while avoiding the
    # families already used by samples. This prevents the default template from
    # using blue/light-blue or other same-family combinations simultaneously.
    used_families = set()
    used_colors = set()
    sample_colors = [None] * int(num_classes)

    sample_picked = _pick_colors_without_used_families(
        sample_candidates, int(num_classes), used_families, used_colors
    )

    for i in range(int(num_classes)):
        if i in class_user_colors and class_user_colors[i]:
            sample_colors[i] = class_user_colors[i]
            used_colors.add(str(class_user_colors[i]).lower())
        else:
            color, family = sample_picked[i]
            sample_colors[i] = color
            used_families.add(family)

    landmark_colors = [None] * int(num_classes)
    landmark_picked = _pick_colors_without_used_families(
        landmark_candidates, int(num_classes), used_families, used_colors
    )

    for i in range(int(num_classes)):
        if i in landmark_user_colors and landmark_user_colors[i]:
            landmark_colors[i] = landmark_user_colors[i]
        else:
            landmark_colors[i] = landmark_picked[i][0]

    return sample_colors, landmark_colors

def _resolve_color_list(color_map: Optional[Dict[Any, Any]], num_classes: int, fallback_palette: str,) -> List[Any]:
    user_colors = _safe_int_key_dict(color_map)
    candidates = _candidate_colors_for_palette(fallback_palette, "sample")
    colors = []

    for i in range(num_classes):
        if i in user_colors and user_colors[i]:
            colors.append(user_colors[i])
        else:
            colors.append(candidates[i % len(candidates)][0])

    return colors

@torch.no_grad()
def extract_input_feature(model, x):
    if hasattr(model, "_make_batch_index"):
        batch = model._make_batch_index(x)
        feat = batch.x_continue
    else:
        feat = x.float()

        if hasattr(model, "continue_idx"):
            feat = feat.index_select(1, model.continue_idx.to(x.device))

        if hasattr(model, "mu") and hasattr(model, "std"):
            feat = ( feat - model.mu.to(x.device)) / (model.std.to(x.device).clamp_min(1e-6))

    return feat

@torch.no_grad()
def collect_predictions(model, dl, dtype, device):
    model.eval()
    preds = []

    for x, y in dl:
        x = x.to(dtype).to(device)
        y = y.to(device)

        _, logits, _ = model(x, y, return_details=True)
        pred = torch.argmax(logits, dim=1)

        preds.extend(pred.cpu().numpy())

    return np.asarray(preds)

def create_umap_video(
    image_dir,
    output_name="umap_training.mp4",
    fps=5,
    frame_prefix="umap_epoch_",
    ffmpeg_path="ffmpeg",
    crf=18,
    preset="medium",
    codec="libx264",
):
    if shutil.which(ffmpeg_path) is None:
        print(_t("umap_warn_ffmpeg_missing"))
        return None

    from common.visualization.files import OrderedDirectoryFiles
    frame_txt = os.path.join(image_dir, "frames.txt")
    with OrderedDirectoryFiles(image_dir, frame_prefix=frame_prefix) as frames:
        if not frames:
            print(_t("umap_warn_no_frames").format(path=image_dir))
            return None
        from common.output_paths import resolve_output_directory
        requested_output = umap_video_path(image_dir, output_name, create=False).resolve()
        output_directory = resolve_output_directory(requested_output.parent,
            [requested_output.name], stage='video')
        output_path = str(umap_video_path(image_dir, output_directory / requested_output.name))
        with open(frame_txt, "w", encoding="utf-8") as handle:
            for path in frames:
                abs_path = os.path.abspath(path).replace("'", "'\\''")
                handle.write(f"file '{abs_path}'\n")

    cmd = [
        ffmpeg_path,
        "-y",

        "-hide_banner",
        "-loglevel",
        "error",

        "-r",
        str(fps),
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        frame_txt,

        "-fps_mode",
        "vfr",

        "-pix_fmt",
        "yuv420p",
        "-c:v",
        str(codec),
        "-preset",
        str(preset),
        "-crf",
        str(crf),
        output_path,
    ]

    try:
        print("\n" + _t("umap_msg_creating_video"))

        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,)

        print("\n" + _t("umap_msg_video_saved").format(path=output_path))

        return output_path

    except Exception as e:
        print("\n" + _t("umap_err_video_failed"))
        print(format_exception(e))
        return None
    finally:
        with contextlib.suppress(OSError):
            os.remove(frame_txt)



# ==========================
# Figure drawing and layout
# ==========================

def _draw_landmarks(v, ax, lm_xy):
    edges = {} if v.visual_config.get("panel_style") == "boxed" else {"edgecolors": "white"}
    for combination_id in range(v.n_comb):
        for class_id in range(v.num_classes):
            points = lm_xy[combination_id, class_id]
            ax.scatter(
                points[:, 0], points[:, 1], s=v.landmark_size,
                color=v.landmark_colors[class_id], marker=v.landmark_marker,
                linewidths=v.landmark_linewidth,
                alpha=v.landmark_alpha, zorder=6, **edges,
            )

def _finish_panel(v, ax, title, note):
    if v.visual_config.get("panel_style") == "boxed":
        ax.set_title(title, loc="center", fontweight="bold", fontsize=12,
                     color="black", pad=6)
        format_axes(v, ax)
        return
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13,
                 color=_TEXT_COLOR, pad=12)
    ax.text(1.0, 1.018, note, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, color=_MUTED_COLOR, clip_on=False)
    format_axes(v, ax)

def _wrong_color(v, class_id):
    if v.visual_config.get("wrong_color_by_class", True):
        return v.sample_colors[class_id]
    return v.wrong_point_color

def _legend(v, ax, handles, anchor):
    legend = ax.legend(
        handles=handles, loc="center", bbox_to_anchor=anchor,
        ncol=len(handles), fontsize=v.legend_fontsize,
        frameon=False, columnspacing=2.3, handletextpad=0.7,
        borderaxespad=0.0, labelcolor=_TEXT_COLOR,
    )
    return legend

def _measure_legend(v):
    """Reserve the largest initial/trained legend at the configured font size."""
    if not v.show_class_legend and not v.show_landmark_legend:
        return 0.0, 0.0
    measure = plt.figure(figsize=(4, 2), dpi=v.dpi)
    ax = measure.add_axes((0, 0, 1, 1))
    width, height = 0.0, 0.0
    try:
        for include_wrong in (False, True):
            v.build_grouped_legend(ax, landmark_num=v.num_lm, include_wrong=include_wrong)
            measure.canvas.draw()
            box = ax.get_legend().get_window_extent(measure.canvas.get_renderer())
            width = max(width, box.width / v.dpi)
            height = max(height, box.height / v.dpi)
    finally:
        plt.close(measure)
    return width, height

def _format_adaptive_figure(v, fig):
    """Fit equal-scale panels and measured decorations once for the whole run."""
    geometry = getattr(v, "_adaptive_geometry", None)
    if geometry is None:
        prepare_layout(v)
        ratio = (v.xlim[1] - v.xlim[0]) / (v.ylim[1] - v.ylim[0])
        budget = max(16.0, (float(v.figsize[0]) - 1.2) * (float(v.figsize[1]) - 1.8) / 2)
        panel_width = float(np.sqrt(budget * ratio))
        panel_height = panel_width / ratio
        scale = min(1.0, 8.0 / max(panel_width, panel_height))
        panel_width, panel_height = panel_width * scale, panel_height * scale
        legend_width, legend_height = _measure_legend(v)
        plt.figure(fig.number)
        fig.set_dpi(v.dpi)
        # The placeholders reserve the same title band for every selected epoch.
        title_height = 0.0
        title_width = 0.0
        if fig._suptitle is not None:
            previous = fig._suptitle.get_text()
            for text in (previous, "Epoch epoch_999999999999"):
                fig._suptitle.set_text(text)
                fig.canvas.draw()
                box = fig._suptitle.get_window_extent(fig.canvas.get_renderer())
                title_height = max(title_height, box.height / v.dpi)
                title_width = max(title_width, box.width / v.dpi)
            fig._suptitle.set_text(previous)
        insets = np.array([0.30, 0.08, 0.28, 0.28])
        outer, gap, legend_gap, title_gap = 0.14, 0.28, 0.18, 0.12
        for _ in range(3):
            left, right, bottom, top = insets
            panels_width = 2 * (panel_width + left + right) + gap
            width = max(panels_width + 2 * outer, legend_width + 2 * outer,
                        title_width + 2 * outer)
            axis_y = outer + legend_height + (legend_gap if legend_height else 0) + bottom
            height = axis_y + panel_height + top + outer
            if title_height:
                height += title_height + title_gap
            # H.264's yuv420p requires both dimensions to be even.
            pixel_width = max(2, int(np.ceil(width * v.dpi / 2)) * 2)
            pixel_height = max(2, int(np.ceil(height * v.dpi / 2)) * 2)
            width = float(np.nextafter(pixel_width / v.dpi, np.inf))
            height = float(np.nextafter(pixel_height / v.dpi, np.inf))
            group_x = (width - panels_width) * 0.5
            axis_x = group_x + left
            positions = (
                (axis_x / width, axis_y / height, panel_width / width, panel_height / height),
                ((axis_x + panel_width + right + gap + left) / width,
                 axis_y / height, panel_width / width, panel_height / height),
                (outer / width, outer / height, (width - 2 * outer) / width,
                 max(legend_height, 0.001) / height),
            )
            fig.set_size_inches(width, height, forward=True)
            for ax, position in zip(fig.axes, positions):
                ax.set_position(position)
            if fig._suptitle is not None:
                fig._suptitle.set_position((0.5, 1 - outer / height))
            fig.canvas.draw()
            required = insets.copy()
            renderer = fig.canvas.get_renderer()
            for ax in fig.axes[:2]:
                box, tight = ax.get_window_extent(renderer), ax.get_tightbbox(renderer)
                required = np.maximum(required, np.array([
                    box.x0 - tight.x0, tight.x1 - box.x1,
                    box.y0 - tight.y0, tight.y1 - box.y1,
                ]) / v.dpi + 0.06)
            if np.all(required <= insets + 1e-8):
                break
            insets = required
        geometry = {"figsize": (width, height), "positions": positions,
                    "title_y": 1 - outer / height,
                    "pixel_size": (pixel_width, pixel_height)}
        v._adaptive_geometry = geometry
        v.figsize = geometry["figsize"]
    fig.set_dpi(v.dpi)
    fig.set_size_inches(*geometry["figsize"], forward=True)
    for ax, position in zip(fig.axes, geometry["positions"]):
        ax.set_position(position)
    for ax in fig.axes[:2]:
        ax.set_xlim(v.xlim)
        ax.set_ylim(v.ylim)
        ax.set_aspect("equal", adjustable="box")
    if fig._suptitle is not None:
        fig._suptitle.set_position((0.5, geometry["title_y"]))

def format_figure(v, fig):
    """Reserve a narrow legend band and a small title margin."""
    if v.visual_config.get("auto_layout", False):
        _format_adaptive_figure(v, fig)
        return
    if v.visual_config.get("panel_style") == "boxed":
        if v.visual_config.get("compact_layout", False):
            positions = (
                (0.029524, 0.179500, 0.465238, 0.732500),
                (0.524048, 0.179500, 0.465238, 0.732500),
                (0.029524, 0.005000, 0.959762, 0.140000),
            )
            for ax, position in zip(fig.axes, positions):
                ax.set_position(position)
            return
        positions = (
            (0.029524, 0.342667, 0.465238, 0.586000),
            (0.524048, 0.342667, 0.465238, 0.586000),
            (0.029524, 0.055000, 0.959762, 0.235000),
        )
        for ax, position in zip(fig.axes, positions):
            ax.set_position(position)
        return
    fig.subplots_adjust(left=0.065, right=0.985,
                        top=0.875 if v.show_title else 0.92,
                        bottom=0.035, wspace=0.20, hspace=0.25)

def new_figure(v, title):
    """Create a styled figure without changing global Matplotlib settings."""
    fig = plt.figure(figsize=v.figsize, facecolor=v.background_color)
    if v.show_title:
        custom_title = v.visual_config.get("title")
        text = str(custom_title).strip() if custom_title is not None else ""
        if not text:
            text = "Landmark UMAP" if title in {"Epoch current", "Epoch final"} else title
        fig.suptitle(text, fontsize=17, fontweight="bold", color=_TEXT_COLOR, y=0.975)
    return fig

def format_axes(v, ax):
    """Keep the original bounds and visibility options with lighter framing."""
    if v.xlim is not None:
        ax.set_xlim(v.xlim)
    if v.ylim is not None:
        ax.set_ylim(v.ylim)
    ax.set_facecolor(v.background_color)
    if not v.show_axes:
        ax.axis("off")
        return
    if v.visual_config.get("panel_style") == "boxed":
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(0.8)
        if v.show_axes_ticks:
            ax.tick_params(axis="both", labelsize=8, colors="black", length=3.5)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_axisbelow(True)
        if v.show_grid:
            ax.grid(True, linewidth=0.4, alpha=0.3)
        else:
            ax.grid(False)
        return
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_BORDER_COLOR)
        ax.spines[side].set_linewidth(0.85)
    if v.show_axes_ticks:
        ax.tick_params(axis="both", labelsize=9, colors=_MUTED_COLOR,
                       color=_BORDER_COLOR, length=3)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.set_xlabel("UMAP 1", fontsize=10, color=_MUTED_COLOR, labelpad=7)
    ax.set_ylabel("UMAP 2", fontsize=10, color=_MUTED_COLOR, labelpad=7)
    ax.set_axisbelow(True)
    if v.show_grid:
        ax.grid(True, color=_GRID_COLOR, linewidth=0.65, alpha=0.85)
    else:
        ax.grid(False)

def draw_dataset_panel(v, ax, xy, labels, pred, lm_xy, title):
    """Use class hues for correct samples and the configured error color."""
    labels = np.asarray(labels)
    pred = np.asarray(pred)
    correct = labels == pred
    for class_id in range(v.num_classes):
        correct_idx = np.where((labels == class_id) & correct)[0]
        if len(correct_idx):
            edge = (v.sample_colors[class_id] if v.visual_config.get("panel_style") == "boxed"
                    else "none")
            ax.scatter(
                xy[correct_idx, 0], xy[correct_idx, 1], s=v.sample_size,
                color=v.sample_colors[class_id], marker=v.sample_marker,
                edgecolors=edge, alpha=v.sample_alpha, rasterized=True, zorder=2,
            )
        wrong_idx = np.where((labels == class_id) & ~correct)[0]
        if v.visual_config.get("panel_style") == "boxed" and v.draw_wrong_as_text:
            for index in wrong_idx:
                ax.text(
                    xy[index, 0], xy[index, 1], f"$\\boldsymbol{{c_{{{class_id}}}}}$",
                    fontsize=max(1.0, v.wrong_size * v.wrong_font_scale),
                    color=_wrong_color(v, class_id), ha="center", va="center",
                    fontweight="bold", alpha=v.wrong_alpha, zorder=5,
                )
        elif len(wrong_idx):
            marker = v.wrong_marker if v.visual_config.get("panel_style") == "boxed" else "x"
            ax.scatter(
                xy[wrong_idx, 0], xy[wrong_idx, 1], s=v.wrong_size,
                color=_wrong_color(v, class_id), marker=marker, linewidths=0.85,
                alpha=v.wrong_alpha, rasterized=True, zorder=3,
            )
    v._draw_landmark_trajectory(ax)
    _draw_landmarks(v, ax, lm_xy)
    accuracy = f"{np.mean(correct):.1%}" if len(correct) else "N/A"
    _finish_panel(v, ax, title, f"n = {len(labels):,}  |  Accuracy = {accuracy}")

def draw_initial_dataset_panel(v, ax, xy, labels, lm_xy, title):
    """Keep the untrained frame neutral; only landmarks carry class colors."""
    edge = (v.initial_sample_color if v.visual_config.get("panel_style") == "boxed"
            else "none")
    ax.scatter(
        xy[:, 0], xy[:, 1], s=v.sample_size, color=v.initial_sample_color,
        marker=v.sample_marker, edgecolors=edge, alpha=v.initial_sample_alpha,
        rasterized=True, zorder=2,
    )
    _draw_landmarks(v, ax, lm_xy)
    _finish_panel(v, ax, title, f"n = {len(labels):,}  |  Untrained")

def build_grouped_legend(v, ax, landmark_num=None, include_wrong=True):
    """Keep the original per-class legend structure with the plotted symbols."""
    ax.axis("off")
    if not v.show_class_legend and not v.show_landmark_legend:
        return
    shown = min(v.num_classes, max(1, v.max_legend_classes))
    combinations = max(1, int(v.n_comb or 1))
    groups = []
    for class_id in range(shown):
        prefix = f"Class {class_id}"
        group = [Line2D([], [], color="none", linestyle="None",
                        label=f"{prefix}: {v._class_name(class_id)}")]
        if v.show_class_legend:
            edge = "none"
            if v.visual_config.get("panel_style") == "boxed":
                edge = v.sample_colors[class_id] if include_wrong else v.initial_sample_color
            group.append(Line2D(
                [], [], marker=v.sample_marker,
                markerfacecolor=(v.sample_colors[class_id] if include_wrong
                                 else v.initial_sample_color),
                markeredgecolor=edge, color="none", linestyle="None",
                markersize=v.legend_marker_size,
                alpha=v.sample_alpha if include_wrong else v.initial_sample_alpha,
                label=f"{prefix} Correct Pred" if include_wrong else f"{prefix} Initial Samples",
            ))
            if include_wrong:
                marker = "x"
                if v.visual_config.get("panel_style") == "boxed":
                    marker = (f"$\\boldsymbol{{c_{{{class_id}}}}}$" if v.draw_wrong_as_text
                              else v.wrong_marker)
                group.append(Line2D(
                    [], [], marker=marker, color=_wrong_color(v, class_id),
                    linestyle="None", markeredgewidth=0.85,
                    markersize=v.legend_marker_size, alpha=v.wrong_alpha,
                    label=f"{prefix} Wrong Pred",
                ))
        if v.show_landmark_legend:
            edge = (v.landmark_colors[class_id] if v.visual_config.get("panel_style") == "boxed"
                    else "white")
            group.append(Line2D(
                [], [], marker=v.landmark_marker,
                markerfacecolor=v.landmark_colors[class_id], markeredgecolor=edge,
                markeredgewidth=v.landmark_linewidth, color="none", linestyle="None",
                markersize=v.legend_marker_size, alpha=v.landmark_alpha,
                label=f"{prefix} Landmark",
            ))
            if landmark_num is not None:
                count = landmark_num * combinations
                label = f"{prefix} Landmark num: {count}"
                if combinations > 1:
                    label += f" ({combinations} combinations)"
                group.append(Line2D([], [], color="none", linestyle="None", label=label))
        groups.append(group)
    if v.num_classes > shown:
        groups.append([Line2D([], [], color="none", linestyle="None",
                              label=f"+ {v.num_classes - shown} more classes")])
    rows = max(len(group) for group in groups)
    handles = []
    for group in groups:
        handles.extend(group)
        handles.extend(Line2D([], [], color="none", linestyle="None", label="")
                       for _ in range(rows - len(group)))
    fontsize = v.legend_fontsize
    for attempt in range(4):
        legend = ax.legend(
            handles=handles, loc="center", bbox_to_anchor=(0.5, 0.5),
            ncol=len(groups), fontsize=fontsize, frameon=True,
            columnspacing=8.0 if v.visual_config.get("compact_layout", False) else 2.0,
            handletextpad=0.7, handlelength=1.2,
            labelspacing=0.32, borderpad=0.65, borderaxespad=0.0,
            labelcolor=_TEXT_COLOR,
        )
        width = legend.get_window_extent().width
        available_width = ax.figure.bbox.width * 0.90
        if v.visual_config.get("auto_layout", False) or width <= available_width or attempt == 3:
            break
        legend.remove()
        fontsize *= available_width / width * 0.98
    legend.get_frame().set_facecolor(v.background_color)
    legend.get_frame().set_edgecolor(_BORDER_COLOR)
    legend.get_frame().set_linewidth(0.8)

def prepare_layout(v, landmark_positions=None):
    """Freeze display bounds for one dataset without changing its coordinates."""
    if not v.visual_config.get("auto_layout", False):
        return
    if getattr(v, "_adaptive_bounds_ready", False):
        return
    bounds_min = np.array([np.inf, np.inf])
    bounds_max = np.array([-np.inf, -np.inf])

    def include(points):
        nonlocal bounds_min, bounds_max
        if points is None:
            return
        points = np.asarray(points).reshape(-1, 2)
        points = points[np.isfinite(points).all(axis=1)]
        if len(points):
            bounds_min = np.minimum(bounds_min, points.min(axis=0))
            bounds_max = np.maximum(bounds_max, points.max(axis=0))

    include(v.train_xy)
    include(v.val_xy)
    if landmark_positions is None:
        include(v.init_lm_xy)
    else:
        for points in landmark_positions:
            include(points)
    if not np.isfinite(bounds_min).all():
        bounds_min, bounds_max = np.array([-0.5, -0.5]), np.array([0.5, 0.5])
    center = bounds_min + (bounds_max - bounds_min) * 0.5
    span = bounds_max - bounds_min
    reference = float(span.max())
    if reference <= 0:
        reference = 1.0
    span = np.maximum(span, reference * 1e-6) * 1.16
    # Expand the short axis for extreme shapes; never crop or stretch the data.
    ratio = float(span[0] / span[1])
    if ratio < 0.4:
        span[0] = span[1] * 0.4
    elif ratio > 2.5:
        span[1] = span[0] / 2.5
    v.xlim = (float(center[0] - span[0] * 0.5), float(center[0] + span[0] * 0.5))
    v.ylim = (float(center[1] - span[1] * 0.5), float(center[1] + span[1] * 0.5))
    v._adaptive_bounds_ready = True



# ==========================
# Trajectory state and model visualization
# ==========================

class LandmarkTrajectoryHistory:
    """Store landmark coordinates with rendered-frame, epoch, and time metadata."""

    def __init__(self):
        self.records: List[Dict[str, Any]] = []
        self.frame_idx = 0
        self.start_timestamp = None

    def clear(self):
        self.records = []
        self.frame_idx = 0
        self.start_timestamp = None

    def __len__(self):
        return len(self.records)

    def record(self, lm_xy, *, epoch=None, timestamp=None, force=False, interval=1, window=1):
        if lm_xy is None:
            return None
        self.frame_idx += 1
        interval = max(1, int(interval or 1))
        window = max(1, int(window or 1))
        should_record = bool(force) or self.frame_idx == 1 or interval <= 1
        if not should_record and (self.frame_idx - 1) % interval == 0:
            should_record = True
        if not should_record:
            return None
        timestamp = time.time() if timestamp is None else float(timestamp)
        if self.start_timestamp is None:
            self.start_timestamp = timestamp
        record = {
            "xy": np.asarray(lm_xy).copy(),
            "epoch": _as_epoch_number(epoch),
            "epoch_raw": epoch,
            "timestamp": timestamp,
            "elapsed_seconds": float(timestamp - self.start_timestamp),
            "frame_idx": int(self.frame_idx),
        }
        self.records.append(record)
        # A window of one denotes the complete history; larger values retain
        # only the latest N recorded UMAP frames.
        if window > 1:
            self.records = self.records[-window:]
            if self.records:
                self.start_timestamp = self.records[0].get("timestamp", self.start_timestamp)
                for item in self.records:
                    item["elapsed_seconds"] = float(item.get("timestamp", 0.0) - self.start_timestamp)
        return record

class LandmarkTrajectoryFadePolicy:
    """Resolve line opacity for each landmark trajectory segment."""

    def __init__(self, visual_config: Optional[Dict[str, Any]] = None):
        cfg = visual_config or {}
        self.fade_out = _as_float_or_none(cfg.get("landmark_trajectory_fade_out"))
        self.basis = _normalize_fade_basis(cfg.get("landmark_trajectory_fade_basis", "epoch"))
        self.rule = _normalize_fade_rule(cfg.get("landmark_trajectory_fade_rule", "older_than"))
        self.time_unit = _normalize_time_unit(cfg.get("landmark_trajectory_fade_time_unit", "seconds"))
        try:
            self.alpha_scale = float(cfg.get("landmark_trajectory_fade_alpha_scale", 0.25))
        except Exception:
            self.alpha_scale = 0.25
        self.alpha_scale = min(1.0, max(0.0, self.alpha_scale))

    @property
    def disables_trajectory(self) -> bool:
        return self.fade_out is not None and self.fade_out <= 0

    @property
    def enabled(self) -> bool:
        return self.fade_out is not None and self.fade_out > 0

    def _threshold_seconds(self) -> float:
        seconds = 0.0 if self.fade_out is None else float(self.fade_out)
        return seconds * 60.0 if self.time_unit == "minutes" else seconds

    def _record_should_fade(self, record: Dict[str, Any], current_record: Dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        if self.basis == "time":
            threshold = self._threshold_seconds()
            if self.rule in {"before", "after"}:
                elapsed = record.get("elapsed_seconds")
                current_elapsed = current_record.get("elapsed_seconds")
                if elapsed is None or current_elapsed is None or float(current_elapsed) < threshold:
                    return False
                return float(elapsed) < threshold if self.rule == "before" else float(elapsed) > threshold
            timestamp = record.get("timestamp")
            current_timestamp = current_record.get("timestamp")
            if timestamp is None or current_timestamp is None:
                return False
            return float(current_timestamp) - float(timestamp) > threshold
        field = "frame_idx" if self.basis == "frame" else "epoch"
        epoch = record.get(field)
        current_epoch = current_record.get(field)
        if epoch is None or current_epoch is None:
            return False
        if self.rule in {"before", "after"}:
            if float(current_epoch) < float(self.fade_out):
                return False
            return float(epoch) < float(self.fade_out) if self.rule == "before" else float(epoch) > float(self.fade_out)
        return float(current_epoch) - float(epoch) > float(self.fade_out)

    def alpha_for_segment(self, start_record: Dict[str, Any], end_record: Dict[str, Any], current_record: Dict[str, Any], base_alpha: float) -> float:
        if self.disables_trajectory:
            return 0.0
        base_alpha = float(base_alpha)
        if self.enabled and self.rule == "linear":
            if self.basis == "frame":
                position = _as_float_or_none(current_record.get("frame_idx"))
                if float(self.fade_out) <= 1:
                    return 0.0
                progress = None if position is None else (position - 1.0) / (float(self.fade_out) - 1.0)
            elif self.basis == "time":
                position = _as_float_or_none(current_record.get("elapsed_seconds"))
                progress = None if position is None else position / self._threshold_seconds()
            else:
                position = _as_float_or_none(current_record.get("epoch"))
                progress = None if position is None else position / float(self.fade_out)
            if progress is None:
                return base_alpha
            return base_alpha * max(0.0, min(1.0, 1.0 - progress))
        if self.enabled and self._record_should_fade(end_record, current_record):
            return base_alpha * self.alpha_scale
        return base_alpha

class LandmarkUMAPVisualizer:

    """Represent landmark u m a p visualizer state for this workflow."""

    def __init__(
        self,
        num_classes,
        output_dir,
        class_names=None,
        model_mode="dense",
        random_state=42,
        apply_log1p=False,
        apply_zscore=False,
        visual_config=None,
    ):
        self.num_classes = int(num_classes)
        # Cached frames may be flushed after the entry restores the caller's cwd.
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

        self.visual_config = _merge_config(visual_config)

        self.class_names = _normalize_class_names(
            class_names,
            self.num_classes,
        )

        self.model_mode = model_mode
        self.random_state = random_state
        self.apply_log1p = bool(apply_log1p)
        self.apply_zscore = bool(apply_zscore)

        # style
        self.sample_size = float(self.visual_config.get("sample_point_size", 2.0))
        self.landmark_size = float(self.visual_config.get("landmark_point_size", 10.0))
        self.wrong_size = float(self.visual_config.get("wrong_point_size", self.sample_size))

        self.sample_alpha = float(self.visual_config.get("sample_alpha", 0.5))
        self.landmark_alpha = float(self.visual_config.get("landmark_alpha", 1.0))
        self.wrong_alpha = float(self.visual_config.get("wrong_alpha", 0.7))

        self.sample_marker = self.visual_config.get("sample_marker", "o")
        self.landmark_marker = self.visual_config.get("landmark_marker", "1")
        self.wrong_marker = self.visual_config.get("wrong_marker", "x")

        self.landmark_linewidth = float(self.visual_config.get("landmark_linewidth", 0.8))

        self.show_landmark_trajectory = bool(
            self.visual_config.get("show_landmark_trajectory", False)
        )
        self.landmark_trajectory_interval = max(
            1, int(self.visual_config.get("landmark_trajectory_interval", 1) or 1)
        )
        self.landmark_trajectory_window = max(
            1, int(self.visual_config.get("landmark_trajectory_window", 1) or 1)
        )
        self.landmark_trajectory_alpha = float(
            self.visual_config.get("landmark_trajectory_alpha", 0.35)
        )
        self.landmark_trajectory_linewidth = float(
            self.visual_config.get("landmark_trajectory_linewidth", 1.2)
        )
        self.landmark_trajectory_global_fade = bool(
            self.visual_config.get("landmark_trajectory_global_fade", False)
        )
        self.landmark_trajectory_global_fade_frames = max(
            1, int(self.visual_config.get("landmark_trajectory_global_fade_frames", 50))
        )
        self.landmark_trajectory_rolling_fade = bool(
            self.visual_config.get("landmark_trajectory_rolling_fade", False)
        )
        self.landmark_trajectory_rolling_frames = max(
            1, int(self.visual_config.get("landmark_trajectory_rolling_frames", 10))
        )
        self.landmark_trajectory_fade_policy = LandmarkTrajectoryFadePolicy(self.visual_config)
        if (not self.landmark_trajectory_global_fade and not self.landmark_trajectory_rolling_fade
                and self.landmark_trajectory_fade_policy.disables_trajectory):
            self.show_landmark_trajectory = False
        self._landmark_trajectory_history = LandmarkTrajectoryHistory()
        self._landmark_trajectory_frame_idx = 0
        self._landmark_trajectory_current_record = None
        self._landmark_trajectory_start_timestamp = None

        self.draw_wrong_as_text = bool(self.visual_config.get("draw_wrong_as_text", True))
        self.wrong_font_scale = float(self.visual_config.get("wrong_font_scale", 2.5))
        self.wrong_point_color = self.visual_config.get("wrong_point_color", "black")

        self.initial_sample_color = self.visual_config.get("initial_sample_color", "black")
        self.initial_sample_alpha = float(self.visual_config.get("initial_sample_alpha", 0.50))

        self.figsize = tuple(self.visual_config.get("figsize", (14, 10)))
        self.dpi = int(self.visual_config.get("dpi", 300))

        self.show_title = bool(self.visual_config.get("show_title", True))
        self.show_axes = bool(self.visual_config.get("show_axes", True))
        self.show_axes_ticks = bool(self.visual_config.get("show_axes_ticks", True))
        self.show_grid = bool(self.visual_config.get("show_grid", False))
        self.background_color = self.visual_config.get("background_color", "white")

        self.show_class_legend = bool(self.visual_config.get("show_class_legend", True))
        self.show_landmark_legend = bool(self.visual_config.get("show_landmark_legend", True))
        self.legend_fontsize = float(self.visual_config.get("legend_fontsize", 10))
        self.legend_marker_size = float(self.visual_config.get("legend_marker_size", 9))
        self.max_legend_classes = int(self.visual_config.get("max_legend_classes", 5))

        sample_palette = self.visual_config.get("sample_color_palette", "tab20")
        landmark_palette = self.visual_config.get("landmark_color_palette", "tab20b")

        self.sample_colors, self.landmark_colors = _resolve_sample_landmark_color_lists(
            self.visual_config.get("class_colors"),
            self.visual_config.get("landmark_colors"),
            self.num_classes,
            sample_palette,
            landmark_palette,
        )

        self.reducer = None
        self.train_xy = None
        self.val_xy = None
        self.train_labels = None
        self.val_labels = None
        self.init_lm_xy = None

        self.n_comb = None
        self.num_cls = self.num_classes
        self.num_lm = None
        self.xlim = None
        self.ylim = None

        self.frame_dir = self.output_dir
        self._tmp_frame_dir = None
        self._use_tmp_frames = False
        self._tmp_flush_free_ratio = float(self.visual_config.get("tmp_flush_free_ratio", 0.15))
        self._tmp_flush_min_free_gb = float(self.visual_config.get("tmp_flush_min_free_gb", 1.0))
        self._tmp_flush_every_n_frames = int(self.visual_config.get("tmp_flush_every_n_frames", 20) or 0)
        self._tmp_saved_since_flush = 0
        self._tmp_finalized = False
        self._setup_frame_storage()

    def _setup_frame_storage(self):
        use_tmp = bool(self.visual_config.get("use_linux_tmp_frames", False))

        if not use_tmp or os.name != "posix" or not os.path.isdir("/dev/shm"):
            return

        try:
            self._tmp_frame_dir = tempfile.mkdtemp(prefix="umap_frames_", dir="/dev/shm")
            self.frame_dir = self._tmp_frame_dir
            self._use_tmp_frames = True
            atexit.register(self.finalize_frame_storage)
            print(
                _t('umap_tmp_frame_dir_enabled').format(tmp_dir=display_path(self._tmp_frame_dir), out_dir=display_path(self.output_dir)),
                flush=True,
            )
        except Exception as e:
            self.frame_dir = self.output_dir
            self._tmp_frame_dir = None
            self._use_tmp_frames = False
            print(
                _t('umap_tmp_frame_dir_failed').format(err=format_exception(e) if get_language() == 'cn' else e),
                flush=True,
            )

    def _move_tmp_frames_to_disk(self):
        if not self._use_tmp_frames or not self._tmp_frame_dir:
            return 0

        moved = 0
        os.makedirs(self.output_dir, exist_ok=True)

        for src in Path(self._tmp_frame_dir).rglob('*'):
            if not src.is_file():
                continue
            dst = Path(self.output_dir) / src.relative_to(self._tmp_frame_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved += 1

        if moved:
            print(
                _t('umap_tmp_frames_flushed').format(count=moved, out_dir=display_path(self.output_dir)),
                flush=True,
            )

        return moved

    def _maybe_flush_tmp_frames(self):
        if not self._use_tmp_frames or not self._tmp_frame_dir:
            return

        try:
            should_flush_by_count = (
                self._tmp_flush_every_n_frames > 0
                and self._tmp_saved_since_flush >= self._tmp_flush_every_n_frames
            )

            usage = shutil.disk_usage(self._tmp_frame_dir)
            free_ratio = usage.free / max(1, usage.total)
            free_gb = usage.free / (1024 ** 3)
            should_flush_by_space = (
                free_ratio <= self._tmp_flush_free_ratio
                or free_gb <= min(self._tmp_flush_min_free_gb, usage.total / (1024 ** 3) * 0.05)
            )

            if should_flush_by_count:
                print(
                    _t('umap_tmp_frames_periodic_flush'),
                    flush=True,
                )
                self._move_tmp_frames_to_disk()
                self._tmp_saved_since_flush = 0

            elif should_flush_by_space and self._tmp_saved_since_flush > 0:
                print(
                    _t('umap_tmp_frames_low_space').format(free_gb=free_gb),
                    flush=True,
                )
                self._move_tmp_frames_to_disk()
                self._tmp_saved_since_flush = 0

        except Exception as e:
            print(
                _t('umap_tmp_frame_check_failed').format(err=format_exception(e) if get_language() == 'cn' else e),
                flush=True,
            )
            self._move_tmp_frames_to_disk()
            self._tmp_saved_since_flush = 0

    def finalize_frame_storage(self):
        if self._tmp_finalized:
            return 0

        moved = self._move_tmp_frames_to_disk()

        if self._tmp_frame_dir and os.path.isdir(self._tmp_frame_dir):
            try:
                shutil.rmtree(self._tmp_frame_dir, ignore_errors=True)
            except Exception:
                pass

        self.frame_dir = self.output_dir
        self._tmp_frame_dir = None
        self._use_tmp_frames = False
        self._tmp_finalized = True
        return moved

    def _class_name(self, c):
        return self.class_names.get(int(c), f"Class {int(c)}")

    def _new_figure(self, title):
        if self.visual_config.get("render_style") == "high_contrast":

            return new_figure(self, title)

        fig = plt.figure(figsize=self.figsize, facecolor=self.background_color,)

        if self.show_title:
            fig.suptitle(title, fontsize=14)

        return fig

    def _format_axes(self, ax):
        if self.visual_config.get("render_style") == "high_contrast":

            return format_axes(self, ax)

        if self.xlim is not None:
            ax.set_xlim(self.xlim)

        if self.ylim is not None:
            ax.set_ylim(self.ylim)

        if not self.show_axes:
            ax.axis("off")
            return

        if self.show_axes_ticks:
            ax.tick_params(axis="both", labelsize=8)
        else:
            ax.set_xticks([])
            ax.set_yticks([])

        if self.show_grid:
            ax.grid(True, linewidth=0.4, alpha=0.3)
        else:
            ax.grid(False)

    @torch.no_grad()
    def extract_features(self, model, dl, device, dtype):
        model.eval()

        feat_all = []
        label_all = []

        for x, y in dl:
            x = x.to(device, dtype=dtype)
            x_continue = extract_input_feature(model, x)

            feat_all.append(x_continue.cpu().numpy())
            label_all.append(y.cpu().numpy())

        feat_all = np.concatenate(feat_all, axis=0)
        label_all = np.concatenate(label_all, axis=0)

        return feat_all, label_all

    @torch.no_grad()
    def extract_landmarks(self, model):
        model.eval()

        pos = model.pos_weight

        if isinstance(pos, torch.nn.Parameter):
            pos = pos.detach().cpu()
        else:
            pos = torch.as_tensor(pos).detach().cpu()

        if pos.ndim == 2:
            pos = pos.view(model.nComb, model.numCls, model.numLM, model.nCon,)
        elif pos.ndim == 4:
            pass
        else:
            raise ValueError(_t("umap_err_unexpected_pos_weight_shape").format(shape=pos.shape))

        return pos.numpy()

    def _inverse_normalize(self, model, feat):
        if self.apply_zscore:
            mu = model.mu.detach().cpu().float().numpy()
            std = model.std.detach().cpu().float().numpy()
            out = feat * std[None, :] + mu[None, :]
        else:
            out = feat.copy()

        if self.apply_log1p:
            out = np.expm1(out)
            out = np.maximum(out, 0)

        return out

    def precompute_sample_umap(self, model, train_dl, val_dl, device, dtype):
        print(_t('matrix_umap_loading_library'), flush=True)
        try:
            import umap
        except ModuleNotFoundError:
            raise ImportError(
                _project_message('project_check_016')
            )

        print(_t('umap_msg_precomputing'), flush=True)
        print(_t('umap_msg_extract_train'), flush=True)
        tr_feat, tr_label = self.extract_features(model, train_dl, device, dtype)
        print(_t('umap_msg_extract_val'), flush=True)
        va_feat, va_label = self.extract_features(model, val_dl, device, dtype)
        print(
            _t('umap_msg_feature_shape').format(train_shape=tr_feat.shape, val_shape=va_feat.shape),
            flush=True,
        )

        self.train_labels = tr_label
        self.val_labels = va_label

        self._tr_feat_normalized = tr_feat
        self._va_feat_normalized = va_feat

        print(_t('umap_msg_extract_landmarks'), flush=True)
        lm = self.extract_landmarks(model)
        n_comb, num_cls, num_lm, n_con = lm.shape

        lm_flat = lm.reshape(n_comb * num_cls * num_lm, n_con)

        tr_feat_orig = self._inverse_normalize(model, tr_feat)
        va_feat_orig = self._inverse_normalize(model, va_feat)
        lm_flat_orig = self._inverse_normalize(model, lm_flat)

        sample_feat = np.concatenate([tr_feat_orig, va_feat_orig], axis=0)

        print(
            _t('umap_msg_fit_reducer').format(count=sample_feat.shape[0]),
            flush=True,
        )
        self.reducer = umap.UMAP(n_neighbors=30, min_dist=0.01, metric="euclidean", random_state=self.random_state,)

        sample_xy = self.reducer.fit_transform(sample_feat)

        tr_n = len(tr_feat_orig)

        self.train_xy = sample_xy[:tr_n]
        self.val_xy = sample_xy[tr_n:]

        print(
            _t('umap_msg_transform_landmarks').format(count=lm_flat_orig.shape[0]),
            flush=True,
        )
        lm_xy = self.reducer.transform(lm_flat_orig)

        self.init_lm_xy = lm_xy.reshape(n_comb, num_cls, num_lm, 2)

        self.n_comb = n_comb
        self.num_cls = num_cls
        self.num_lm = num_lm
        self.num_classes = num_cls

        plot_xy = np.concatenate([sample_xy, lm_xy], axis=0)

        all_x = plot_xy[:, 0]
        all_y = plot_xy[:, 1]

        xm = (all_x.max() - all_x.min()) * 0.08
        ym = (all_y.max() - all_y.min()) * 0.08

        self.xlim = (all_x.min() - xm, all_x.max() + xm)
        self.ylim = (all_y.min() - ym, all_y.max() + ym)

        self.reset_landmark_trajectory()

        print(_t('umap_msg_done'), flush=True)

    @torch.no_grad()
    def transform_landmarks(self, model):
        if self.reducer is None:
            raise RuntimeError(_t('matrix_umap_reducer_uninitialized'))

        lm = self.extract_landmarks(model)

        n_comb, num_cls, num_lm, n_con = lm.shape
        lm_flat = lm.reshape(n_comb * num_cls * num_lm, n_con)
        lm_flat_orig = self._inverse_normalize(model, lm_flat)

        expected_dim = self.reducer._raw_data.shape[1]

        if lm_flat_orig.shape[1] != expected_dim:
            raise ValueError(_t('matrix_umap_dimension_mismatch').format(
                landmark_dim=lm_flat_orig.shape[1], fitted_dim=expected_dim))

        lm_xy = self.reducer.transform(lm_flat_orig)

        return lm_xy.reshape(n_comb, num_cls, num_lm, 2)

    # ==========================
    # Landmark trajectory recording and drawing
    # ==========================
    def reset_landmark_trajectory(self):
        """Clear landmark trajectory history before a new render sequence."""
        self._landmark_trajectory_history.clear()
        self._landmark_trajectory_frame_idx = 0
        self._landmark_trajectory_current_record = None
        self._landmark_trajectory_start_timestamp = None

    def _record_landmark_trajectory(self, lm_xy, epoch=None, force=False):
        """Record one trajectory point with epoch and time metadata."""
        if not self.show_landmark_trajectory:
            return None
        interval = self.landmark_trajectory_interval
        window = self.landmark_trajectory_window
        if self.landmark_trajectory_global_fade or self.landmark_trajectory_rolling_fade:
            interval = 1
            window = (self.landmark_trajectory_rolling_frames + 1 if self.landmark_trajectory_rolling_fade
                      else self.landmark_trajectory_global_fade_frames + 1)
        elif self.visual_config.get("landmark_trajectory_mode") == "lag":
            lag = max(1, int(self.visual_config.get("landmark_trajectory_lag", 5) or 5))
            interval = 1
            window = lag + 1
        timestamp = time.time()
        if self._landmark_trajectory_start_timestamp is None:
            self._landmark_trajectory_start_timestamp = timestamp
        previous_record = self._landmark_trajectory_current_record or {}
        epoch_number = _as_epoch_number(epoch)
        self._landmark_trajectory_current_record = {
            "frame_idx": self._landmark_trajectory_history.frame_idx + 1,
            "epoch": previous_record.get("epoch") if epoch_number is None else epoch_number,
            "timestamp": timestamp,
            "elapsed_seconds": timestamp - self._landmark_trajectory_start_timestamp,
        }
        record = self._landmark_trajectory_history.record(
            lm_xy,
            epoch=epoch,
            timestamp=timestamp,
            force=force,
            interval=interval,
            window=window,
        )
        self._landmark_trajectory_frame_idx = self._landmark_trajectory_history.frame_idx
        return record

    def _draw_fading_trajectory(self, ax, records):
        """Draw adjacent historical positions with opt-in opacity effects."""
        frame = self._landmark_trajectory_frame_idx
        alpha = self.landmark_trajectory_alpha
        if self.landmark_trajectory_global_fade:
            cutoff = self.landmark_trajectory_global_fade_frames
            alpha *= (max(0.0, min(1.0, (cutoff - frame) / (cutoff - 1.0)))
                      if cutoff > 1 else 0.0)
        if alpha <= 0:
            return
        first_xy = np.asarray(records[0].get("xy"))
        if first_xy.ndim != 4 or first_xy.shape[-1] != 2:
            return
        n_comb = min(first_xy.shape[0], int(self.n_comb or first_xy.shape[0]))
        n_cls = min(first_xy.shape[1], self.num_classes)
        n_lm = first_xy.shape[2]
        segments, colors = [], []
        for previous, current in zip(records[:-1], records[1:]):
            segment_alpha = alpha
            if self.landmark_trajectory_rolling_fade:
                tail = self.landmark_trajectory_rolling_frames
                if previous["frame_idx"] < frame - tail:
                    continue
                segment_alpha *= max(0.0, 1.0 - (frame - current["frame_idx"]) / float(tail))
            if segment_alpha <= 0:
                continue
            previous_xy = np.asarray(previous.get("xy"))
            current_xy = np.asarray(current.get("xy"))
            if previous_xy.shape != current_xy.shape or previous_xy.ndim != 4 or previous_xy.shape[-1] != 2:
                continue
            count_comb = min(n_comb, previous_xy.shape[0])
            count_cls = min(n_cls, previous_xy.shape[1])
            count_lm = min(n_lm, previous_xy.shape[2])
            if not count_comb or not count_cls or not count_lm:
                continue
            previous_xy = previous_xy[:count_comb, :count_cls, :count_lm]
            current_xy = current_xy[:count_comb, :count_cls, :count_lm]
            segments.append(np.stack([previous_xy, current_xy], axis=-2).reshape(-1, 2, 2))
            class_colors = np.asarray([to_rgba(self.landmark_colors[c]) for c in range(count_cls)])
            rgba = np.broadcast_to(class_colors[None, :, None, :], (count_comb, count_cls, count_lm, 4)).copy()
            rgba[..., 3] = segment_alpha
            colors.append(rgba.reshape(-1, 4))
        if segments:
            ax.add_collection(LineCollection(
                np.concatenate(segments), colors=np.concatenate(colors),
                linewidths=self.landmark_trajectory_linewidth, zorder=3,
                capstyle=plt.rcParams["lines.solid_capstyle"],
                joinstyle=plt.rcParams["lines.solid_joinstyle"],
                antialiaseds=plt.rcParams["lines.antialiased"],
            ))

    def _draw_landmark_trajectory(self, ax):
        """Draw the configured segments from the recorded landmark history."""
        if not self.show_landmark_trajectory:
            return
        records = list(self._landmark_trajectory_history.records)
        if len(records) < 2:
            return
        if self.landmark_trajectory_global_fade or self.landmark_trajectory_rolling_fade:
            self._draw_fading_trajectory(ax, records)
            return
        current_record = records[-1]
        if self.visual_config.get("landmark_trajectory_mode") == "lag":
            lag = max(1, int(self.visual_config.get("landmark_trajectory_lag", 5) or 5))
            previous_frame_idx = current_record["frame_idx"] - lag
            previous_record = next(
                (record for record in records if record["frame_idx"] == previous_frame_idx),
                None,
            )
            if previous_record is None:
                return
            records = [previous_record, current_record]
        first_xy = records[0].get("xy")
        if first_xy is None:
            return
        first_xy = np.asarray(first_xy)
        if first_xy.ndim != 4 or first_xy.shape[-1] != 2:
            return
        n_comb, n_cls, n_lm, _ = first_xy.shape
        n_comb = min(n_comb, int(self.n_comb or n_comb))
        n_cls = min(n_cls, self.num_classes)
        for seg_idx in range(1, len(records)):
            previous = records[seg_idx - 1]
            current = records[seg_idx]
            previous_xy = np.asarray(previous.get("xy"))
            current_xy = np.asarray(current.get("xy"))
            if previous_xy.shape != current_xy.shape:
                continue
            if previous_xy.ndim != 4 or previous_xy.shape[-1] != 2:
                continue
            fade_record = current_record
            if self.landmark_trajectory_fade_policy.rule == "linear" or self.landmark_trajectory_fade_policy.basis == "frame":
                fade_record = self._landmark_trajectory_current_record or current_record
            alpha = self.landmark_trajectory_fade_policy.alpha_for_segment(
                previous, current, fade_record, self.landmark_trajectory_alpha
            )
            if alpha <= 0:
                continue
            segment_combinations = min(n_comb, previous_xy.shape[0])
            segment_classes = min(n_cls, previous_xy.shape[1])
            segment_landmarks = min(n_lm, previous_xy.shape[2])
            for combination_id in range(segment_combinations):
                for class_id in range(segment_classes):
                    color = self.landmark_colors[class_id]
                    for landmark_id in range(segment_landmarks):
                        points = np.stack(
                            [
                                previous_xy[combination_id, class_id, landmark_id, :],
                                current_xy[combination_id, class_id, landmark_id, :],
                            ],
                            axis=0,
                        )
                        ax.plot(
                            points[:, 0],
                            points[:, 1],
                            color=color,
                            linewidth=self.landmark_trajectory_linewidth,
                            alpha=alpha,
                            zorder=3,
                        )

    def draw_dataset_panel(self, ax, xy, labels, pred, lm_xy, title):
        if self.visual_config.get("render_style") == "high_contrast":

            return draw_dataset_panel(self, ax, xy, labels, pred, lm_xy, title)

        labels = np.asarray(labels)
        pred = np.asarray(pred)
    
        correct = labels == pred
    
        # ==========================
        # Correct samples
        # ==========================
        for c in range(self.num_classes):
            idx = np.where((labels == c) & correct)[0]
    
            if len(idx) == 0:
                continue
    
            ax.scatter(
                xy[idx, 0],
                xy[idx, 1],
                s=self.sample_size,
                color=self.sample_colors[c],
                marker=self.sample_marker,
                alpha=self.sample_alpha,
                rasterized=True,
                zorder=2,
            )
    
        # ==========================
        # Wrong samples
        # wrong_point_size controls wrong sample size independently.
        # ==========================
        wrong_idx = np.where(~correct)[0]
    
        if self.draw_wrong_as_text:
            for idx in wrong_idx:
                cls = int(labels[idx])
    
                ax.text(
                    xy[idx, 0],
                    xy[idx, 1],
                    f"$\\boldsymbol{{c_{{{cls}}}}}$",
                    fontsize=max(1.0, self.wrong_size * self.wrong_font_scale),
                    color=self.wrong_point_color,
                    ha="center",
                    va="center",
                    fontweight="bold",
                    alpha=self.wrong_alpha,
                    zorder=5,
                )
        else:
            if len(wrong_idx) > 0:
                ax.scatter(
                    xy[wrong_idx, 0],
                    xy[wrong_idx, 1],
                    s=self.wrong_size,
                    color=self.wrong_point_color,
                    marker=self.wrong_marker,
                    alpha=self.wrong_alpha,
                    zorder=5,
                )

        # Draw trajectory lines below the current landmark markers.
        self._draw_landmark_trajectory(ax)
    
        # ==========================
        # Landmarks
        # ==========================
        for comb_id in range(self.n_comb):
            for c in range(self.num_classes):
                lm_sub = lm_xy[comb_id, c]
    
                ax.scatter(
                    lm_sub[:, 0],
                    lm_sub[:, 1],
                    s=self.landmark_size,
                    color=self.landmark_colors[c],
                    marker=self.landmark_marker,
                    linewidths=self.landmark_linewidth,
                    alpha=self.landmark_alpha,
                    zorder=4,
                )
    
        ax.set_title(title, fontweight="bold")
        self._format_axes(ax)

    def draw_initial_dataset_panel(self, ax, xy, labels, lm_xy, title):
        if self.visual_config.get("render_style") == "high_contrast":

            return draw_initial_dataset_panel(self, ax, xy, labels, lm_xy, title)

        labels = np.asarray(labels)
    
        # Match the original untrained figure by drawing samples in black.
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=self.sample_size,
            color=self.initial_sample_color,
            marker=self.sample_marker,
            alpha=self.initial_sample_alpha,
            rasterized=True,
            zorder=2,
        )
    
        # Retain class-specific landmark colors in the untrained figure.
        for comb_id in range(self.n_comb):
            for c in range(self.num_classes):
                lm_sub = lm_xy[comb_id, c]
    
                ax.scatter(
                    lm_sub[:, 0],
                    lm_sub[:, 1],
                    s=self.landmark_size,
                    color=self.landmark_colors[c],
                    marker=self.landmark_marker,
                    linewidths=self.landmark_linewidth,
                    alpha=self.landmark_alpha,
                    zorder=4,
                )
    
        ax.set_title(title, fontweight="bold")
        self._format_axes(ax)

    def build_grouped_legend(self, ax, landmark_num=None, include_wrong=True):
        if self.visual_config.get("render_style") == "high_contrast":

            return build_grouped_legend(self, ax, landmark_num, include_wrong)

        if not self.show_class_legend and not self.show_landmark_legend:
            ax.axis("off")
            return
    
        if self.num_classes <= self.max_legend_classes:
            show_classes = self.num_classes
        else:
            show_classes = self.max_legend_classes
    
        # Legend wrong marker size follows wrong_point_size.
        wrong_legend_marker_size = max(
            self.legend_marker_size,
            self.legend_marker_size * (self.wrong_size / max(self.sample_size, 1e-6)),
        )
    
        grouped_handles = []
    
        for c in range(show_classes):
            cname = self._class_name(c)
    
            class_handles = [
                Line2D(
                    [],
                    [],
                    color="none",
                    marker=None,
                    linestyle="None",
                    label=f"Class {c}: {cname}",
                )
            ]
    
            if include_wrong:
                if self.show_class_legend:
                    class_handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker=self.sample_marker,
                            color="w",
                            markerfacecolor=self.sample_colors[c],
                            markeredgecolor=self.sample_colors[c],
                            markersize=self.legend_marker_size,
                            alpha=self.sample_alpha,
                            linestyle="None",
                            label=f"Class {c} Correct Pred",
                        )
                    )
    
                    if self.draw_wrong_as_text:
                        class_handles.append(
                            Line2D(
                                [0],
                                [0],
                                marker=f"$\\boldsymbol{{c_{{{c}}}}}$",
                                color=self.wrong_point_color,
                                linestyle="None",
                                markersize=wrong_legend_marker_size,
                                alpha=self.wrong_alpha,
                                label=f"Class {c} Wrong Pred",
                            )
                        )
                    else:
                        class_handles.append(
                            Line2D(
                                [0],
                                [0],
                                marker=self.wrong_marker,
                                color=self.wrong_point_color,
                                markerfacecolor=self.wrong_point_color,
                                markeredgecolor=self.wrong_point_color,
                                linestyle="None",
                                markersize=wrong_legend_marker_size,
                                alpha=self.wrong_alpha,
                                label=f"Class {c} Wrong Pred",
                            )
                        )
    
            else:
                if self.show_class_legend:
                    class_handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker=self.sample_marker,
                            color=self.initial_sample_color,
                            markerfacecolor=self.initial_sample_color,
                            markeredgecolor=self.initial_sample_color,
                            linestyle="None",
                            markersize=self.legend_marker_size,
                            alpha=self.initial_sample_alpha,
                            label="Initial Sample",
                        )
                    )
    
            if self.show_landmark_legend:
                class_handles.append(
                    Line2D(
                        [0],
                        [0],
                        marker=self.landmark_marker,
                        color=self.landmark_colors[c],
                        linestyle="None",
                        markersize=self.legend_marker_size + 1,
                        alpha=self.landmark_alpha,
                        label=f"Class {c} Landmark",
                    )
                )
    
                if landmark_num is not None:
                    class_handles.append(
                        Line2D(
                            [],
                            [],
                            color="none",
                            marker=None,
                            linestyle="None",
                            label=f"Class {c} Landmark num: {landmark_num}",
                        )
                    )
    
            grouped_handles.append(class_handles)
    
        if self.num_classes > show_classes:
            if include_wrong:
                grouped_handles.append(
                    [
                        Line2D([], [], linestyle="None", label="Other Classes"),
                        Line2D(
                            [0],
                            [0],
                            marker=self.sample_marker,
                            color="gray",
                            markerfacecolor="gray",
                            markeredgecolor="gray",
                            linestyle="None",
                            markersize=self.legend_marker_size,
                            alpha=self.sample_alpha,
                            label="Correct Pred",
                        ),
                        Line2D(
                            [0],
                            [0],
                            marker="$\\mathrm{c}$",
                            color=self.wrong_point_color,
                            linestyle="None",
                            markersize=wrong_legend_marker_size,
                            alpha=self.wrong_alpha,
                            label="Wrong Pred",
                        ),
                        Line2D(
                            [0],
                            [0],
                            marker=self.landmark_marker,
                            color="gray",
                            linestyle="None",
                            markersize=self.legend_marker_size + 1,
                            alpha=self.landmark_alpha,
                            label="Landmark",
                        ),
                        Line2D([], [], linestyle="None", label="..."),
                    ]
                )
            else:
                grouped_handles.append(
                    [
                        Line2D([], [], linestyle="None", label="Other Classes"),
                        Line2D(
                            [0],
                            [0],
                            marker=self.sample_marker,
                            color=self.initial_sample_color,
                            markerfacecolor=self.initial_sample_color,
                            markeredgecolor=self.initial_sample_color,
                            linestyle="None",
                            markersize=self.legend_marker_size,
                            alpha=self.initial_sample_alpha,
                            label="Initial Sample",
                        ),
                        Line2D(
                            [0],
                            [0],
                            marker=self.landmark_marker,
                            color="gray",
                            linestyle="None",
                            markersize=self.legend_marker_size + 1,
                            alpha=self.landmark_alpha,
                            label="Landmark",
                        ),
                        Line2D([], [], linestyle="None", label="..."),
                    ]
                )
    
        max_rows = max(len(group) for group in grouped_handles)
    
        handles = []
    
        for group in grouped_handles:
            group = list(group)
    
            while len(group) < max_rows:
                group.append(
                    Line2D(
                        [],
                        [],
                        linestyle="None",
                        label="",
                    )
                )
    
            for row in range(max_rows):
                handles.append(group[row])
    
        ax.legend(
            handles=handles,
            loc="center",
            ncol=len(grouped_handles),
            fontsize=self.legend_fontsize,
            frameon=True,
            columnspacing=2.0,
            handletextpad=0.8,
        )
    
        ax.axis("off")

    def prepare_layout(self, landmark_positions=None):
        if self.visual_config.get("auto_layout", False):

            prepare_layout(self, landmark_positions)

    def draw_epoch0(self, filename=None):
        if self.train_xy is None or self.val_xy is None:
            raise RuntimeError(_t('matrix_umap_coordinates_unavailable'))

        self.prepare_layout([self.init_lm_xy])
        self._record_landmark_trajectory(self.init_lm_xy, epoch=0, force=True)

        fig = self._new_figure("Untrained")
        gs = GridSpec(2, 2, height_ratios=[12, 2] if self.visual_config.get("render_style") == "high_contrast" else [12, 6])

        ax_train = fig.add_subplot(gs[0, 0])
        ax_val = fig.add_subplot(gs[0, 1])
        ax_legend = fig.add_subplot(gs[1, :])

        self.draw_initial_dataset_panel(ax_train, self.train_xy, self.train_labels, self.init_lm_xy, "Train Set",)

        self.draw_initial_dataset_panel(ax_val, self.val_xy, self.val_labels, self.init_lm_xy, "Validation Set",)

        self.build_grouped_legend(ax_legend, landmark_num=self.init_lm_xy.shape[2], include_wrong=False,)

        if self.visual_config.get("render_style") == "high_contrast" or self.visual_config.get("auto_layout", False):

            format_figure(self, fig)
        else:
            plt.tight_layout()

        if filename is None:
            frame_prefix = self.visual_config.get("frame_prefix", "umap_epoch_")
            out_path = str(umap_frame_path(self.frame_dir, 'init', frame_prefix))
        else:
            out_path = os.path.join(self.frame_dir, filename)

        plt.savefig(out_path, dpi=self.dpi)
        plt.close(fig)
        if self._use_tmp_frames:
            self._tmp_saved_since_flush += 1
        self._maybe_flush_tmp_frames()

        return out_path

    @torch.no_grad()
    def draw_epoch(self, epoch, model, train_pred, val_pred, landmark_xy=None):
        if self.train_xy is None or self.val_xy is None:
            raise RuntimeError(_t('matrix_umap_coordinates_unavailable'))

        lm_xy = self.transform_landmarks(model) if landmark_xy is None else landmark_xy
        self.prepare_layout([lm_xy])
        self._record_landmark_trajectory(lm_xy, epoch=epoch)

        fig = self._new_figure(f"Epoch {epoch}")
        gs = GridSpec(2, 2, height_ratios=[12, 2] if self.visual_config.get("render_style") == "high_contrast" else [12, 6])

        ax_train = fig.add_subplot(gs[0, 0])
        ax_val = fig.add_subplot(gs[0, 1])
        ax_legend = fig.add_subplot(gs[1, :])

        self.draw_dataset_panel(ax_train, self.train_xy, self.train_labels, train_pred, lm_xy, "Train Set",)

        self.draw_dataset_panel(ax_val, self.val_xy, self.val_labels, val_pred, lm_xy, "Validation Set",)

        self.build_grouped_legend(ax_legend, landmark_num=self.init_lm_xy.shape[2], include_wrong=True,)

        if self.visual_config.get("render_style") == "high_contrast" or self.visual_config.get("auto_layout", False):

            format_figure(self, fig)
        else:
            plt.tight_layout()

        frame_prefix = self.visual_config.get("frame_prefix", "umap_epoch_")

        out_path = str(umap_frame_path(self.frame_dir, epoch, frame_prefix))

        plt.savefig(out_path, dpi=self.dpi)
        plt.close(fig)
        if self._use_tmp_frames:
            self._tmp_saved_since_flush += 1
        self._maybe_flush_tmp_frames()

        return out_path

    @torch.no_grad()
    def draw_final(self, model, train_pred, val_pred, name="final"):
        return self.draw_epoch(name, model, train_pred, val_pred)
