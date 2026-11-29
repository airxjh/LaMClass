#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Visualization settings, templates and parameter editing.

Responsibilities
----------------
- Load templates, merge overrides and validate effective plot settings.
- Present editable settings without generating simulated preview images.
"""

from __future__ import annotations

from common.cli_help import t as _project_message


from common.cli_help import language as get_language, set_language as set_ui_language, t as _translate, register_messages, input_aliases, print_menu, print_heading, format_exception
import json
import ast
import os
import re
import unicodedata
from copy import deepcopy
from typing import Any, Dict, Mapping, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors


# ==========================
# Shared interface language catalog
# ==========================
TRANS_MAP: Dict[str, Any] = {}


def set_visual_language(lang=None, trans_map=None):
    global TRANS_MAP
    set_ui_language(lang)
    if trans_map is not None:
        TRANS_MAP = dict(trans_map)
        register_messages(TRANS_MAP)


def _vt(key: str, default_fallback: Optional[str] = None) -> str:
    return _translate(key)


def _vt_fig(key: str, default_fallback: Optional[str] = None) -> str:
    return _translate(key, _language='en')


# ==========================
# Contextual help for visualization configuration
# ==========================
def _visual_config_help(topic: str, current: Any = None) -> None:
    body = _vt('matrix_visual_config_help_' + topic)
    if topic in {'template', 'template_file', 'save_path'}:
        is_path = topic in {'template_file', 'save_path'}
        current_text = json.dumps(current, ensure_ascii=False, default=str)
        body = '\n'.join([
            _vt('matrix_visual_parameter_name').format(name=topic),
            _vt('matrix_visual_parameter_type').format(
                kind=_vt('matrix_parameter_path_type') if is_path else _vt('matrix_parameter_text_type')),
            _vt('matrix_parameter_description').format(description=body),
            _vt('matrix_parameter_current_value').format(value=current_text),
        ])
        if is_path:
            body += '\n\n' + _vt('matrix_parameter_current_location').format(path=os.path.abspath(os.getcwd()))
    print('\n┌' + '─' * 64)
    print('│ ' + (_vt('matrix_visual_parameter_title').format(name=topic)
                  if topic in {'template', 'template_file', 'save_path'} else
                  _vt('matrix_visual_help_title')))
    print('├' + '─' * 64)
    print(body.rstrip())
    print('└' + '─' * 64 + '\n')


def _visual_config_parameter_detail(name: str, config: Mapping[str, Any]) -> None:
    """Show the active visualization setting or its unchanged default."""
    value = config.get(name, SYSTEM_DEFAULTS[name])
    is_path = name.endswith('_path')
    kind = (_vt('matrix_parameter_path_type') if is_path else
            _vt('matrix_visual_type_boolean') if isinstance(value, bool) else
            _vt('matrix_visual_type_integer') if isinstance(value, int) else
            _vt('matrix_visual_type_decimal') if isinstance(value, float) else
            _vt('matrix_visual_type_list') if isinstance(value, list) else
            _vt('matrix_visual_type_mapping') if isinstance(value, dict) else
            _vt('matrix_parameter_text_type'))
    lines = [
        _vt('matrix_visual_parameter_name').format(name=name),
        _vt('matrix_visual_parameter_type').format(kind=kind),
        _vt('matrix_parameter_description').format(description=_vt('matrix_visual_param_' + name)),
        _vt('matrix_parameter_current_value').format(
            value=json.dumps(value, ensure_ascii=False, default=str)),
    ]
    if is_path:
        lines.extend(('', _vt('matrix_parameter_current_location').format(path=os.path.abspath(os.getcwd()))))
    print('\n┌' + '─' * 64)
    print('│ ' + _vt('matrix_visual_parameter_title').format(name=name))
    print('├' + '─' * 64)
    print('\n'.join(lines))
    print('└' + '─' * 64 + '\n')


def _visual_config_input(prompt: str, topic: str, current: Any = None,
                         config: Optional[Mapping[str, Any]] = None) -> str:
    while True:
        value = input(prompt).strip()
        if value == '?':
            _visual_config_help(topic, current)
            continue
        if topic == 'parameters' and value.startswith('? ') and config is not None:
            name = value[2:].strip()
            if name in SYSTEM_DEFAULTS:
                _visual_config_parameter_detail(name, config)
            else:
                _visual_config_help(topic)
            continue
        return value


# ==========================
# Display-width helpers for aligned Chinese / English table output
# ==========================
def display_width(text: Any) -> int:
    s = str(text)
    width = 0

    for ch in s:
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            width += 2
        else:
            width += 1

    return width


def pad_display(text: Any, width: int, align: str = "left") -> str:
    s = str(text)
    diff = max(0, width - display_width(s))

    if align == "right":
        return " " * diff + s

    return s + " " * diff


# ==========================
# Preview helper
# ==========================
# ==========================
# Built-in defaults and templates
# ==========================
# ==========================
# Academic / colorblind-friendly palette defaults
# ==========================
ACADEMIC_COLOR_LIMIT = 20

ACADEMIC_SAMPLE_COLORS = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#8C564B", "#393B79",
    "#7F7F7F", "#BCBD22", "#9467BD", "#637939", "#8C6D31",
    "#843C39", "#17BECF", "#7B4173", "#5254A3", "#6B6ECF",
    "#8CA252", "#BD9E39", "#A55194", "#D62728", "#6B6B6B",
]

ACADEMIC_LANDMARK_COLORS = [
    "#E41A1C", "#00BFC4", "#F0E442", "#F781BF", "#C7C7C7",
    "#56B4E9", "#FDB462", "#FB8072", "#CAB2D6", "#4DAF4A",
    "#B3DE69", "#9EDAE5", "#F7B6D2", "#DBDB8D", "#AEC7E8",
    "#FFBB78", "#98DF8A", "#C49C94", "#C5B0D5", "#E7BA52",
]

def academic_color_map(num_classes: int, colors: list[str]) -> Dict[str, str]:
    n = min(int(num_classes), len(colors), ACADEMIC_COLOR_LIMIT)
    return {str(i): colors[i] for i in range(n)}

SYSTEM_DEFAULTS: Dict[str, Any] = {
    "enable_visualization": False,
    "language": None,

    "template": "default",
    "vis_interval": 1,
    "make_video": True,
    "only_final": False,

    # Point style - original default style
    "sample_point_size": 1.3,
    "landmark_point_size": 10.0,

    # Important:
    # default wrong size equals sample size.
    # Wrong samples are controlled independently from sample_point_size.
    "wrong_point_size": 1.3,

    "sample_marker": "o",
    "landmark_marker": "1",
    "wrong_marker": "text",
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

    # Alpha - original default style
    "sample_alpha": 0.5,
    "landmark_alpha": 1.00,
    "wrong_alpha": 0.70,

    # Initial frame style
    "initial_sample_color": "black",
    "initial_sample_alpha": 0.50,

    # Wrong prediction style
    "draw_wrong_as_text": True,
    "wrong_font_scale": 2.50,
    "wrong_point_color": "black",

    # Class metadata and colors
    "class_name_map": {},
    "class_colors": {},
    "landmark_colors": {},
    "sample_color_palette": "academic",
    "landmark_color_palette": "academic_landmark",

    # Legend
    "show_class_legend": True,
    "show_landmark_legend": True,
    "legend_position": "bottom",
    "legend_fontsize": 10,
    "legend_marker_size": 9,
    "max_legend_classes": 5,

    # Figure - original default style
    "figsize": [14, 10],
    "dpi": 300,
    "title": None,
    "show_title": True,
    "show_axes": True,
    "show_axes_ticks": True,
    "show_grid": False,
    "background_color": "white",

    # Video
    "fps": 20,
    "video_name": "umap_training.mp4",
    "keep_frames": True,
    "ffmpeg_path": "ffmpeg",

    # Linux tmp frame cache safety. 0 disables periodic flushing.
    "use_linux_tmp_frames": False,
    "tmp_flush_free_ratio": 0.15,
    "tmp_flush_min_free_gb": 1.0,
    "tmp_flush_every_n_frames": 20,
}

_VALIDATION_TEMPLATES: Dict[str, Dict[str, Any]] = {}

# ==========================
# Template helpers
# ==========================
def list_templates() -> Dict[str, str]:
    names = ('default', 'many_points', 'landmark_focus')
    return {name: _vt(f'vis_template_{name}') for name in names}


def get_template(name: Optional[str]) -> Dict[str, Any]:
    from pathlib import Path
    from common.configuration import read_json, PROJECT_ROOT
    name = (name or 'default').strip()
    if name == 'publication':
        name = 'default'
    elif Path(name).name == 'publication.json':
        legacy_path = PROJECT_ROOT / 'src/common/resources/visualization/publication.json'
        if not Path(name).is_file() and Path(name).resolve() == legacy_path.resolve():
            name = 'default'
    path = PROJECT_ROOT / 'src/common/resources/visualization' / (name + '.json') if name in list_templates() else Path(name)
    values = read_json(path)
    values['template'] = name
    return values


# ==========================
# Dict / class metadata helpers
# ==========================
def _normalize_key_dict(d: Optional[Mapping[Any, Any]]) -> Dict[str, Any]:
    if not d:
        return {}

    return {str(k): v for k, v in dict(d).items()}


def infer_class_info(
    dataset: Any,
    fallback_num_classes: Optional[int] = None,
    class_names: Optional[Mapping[Any, Any]] = None,
) -> Dict[str, Any]:
    if hasattr(dataset, "y"):
        unique_labels = np.unique(np.asarray(dataset.y))
        num_classes = int(len(unique_labels))

    elif fallback_num_classes is not None:
        num_classes = int(fallback_num_classes)

    else:
        labels = []

        for i in range(len(dataset)):
            item = dataset[i]
            y = item[1]
            labels.append(int(y.item() if hasattr(y, "item") else y))

        num_classes = int(len(set(labels)))

    if class_names:
        name_map = _normalize_key_dict(class_names)

    elif hasattr(dataset, "label_mapping"):
        name_map = _normalize_key_dict(dataset.label_mapping)

    else:
        name_map = {}

    for i in range(num_classes):
        name_map.setdefault(str(i), f"Class {i}")

    return {
        "num_classes": num_classes,
        "class_name_map": name_map,
    }


def _palette_color(palette: str, idx: int, total: int) -> str:
    cmap = plt.colormaps.get_cmap(palette)

    if total <= 1:
        value = 0.0
    else:
        value = idx / max(1, total - 1)

    return mcolors.to_hex(cmap(value), keep_alpha=False)


def generate_palette_colors(num_classes: int, palette: str) -> Dict[str, str]:
    palette_key = str(palette or "").strip().lower()

    if palette_key in {"academic", "okabe_ito", "okabe-ito", "colorblind"}:
        return academic_color_map(int(num_classes), ACADEMIC_SAMPLE_COLORS)

    if palette_key in {"academic_landmark", "landmark_academic", "okabe_ito_landmark", "okabe-ito-landmark"}:
        return academic_color_map(int(num_classes), ACADEMIC_LANDMARK_COLORS)

    return {
        str(i): _palette_color(palette, i, int(num_classes))
        for i in range(int(num_classes))
    }


def ensure_distinct_landmark_colors(
    class_colors: Mapping[str, str],
    landmark_colors: Dict[str, str],
    palette: str,
) -> Dict[str, str]:
    n = len(class_colors)
    out = dict(landmark_colors)

    for k, sample_color in class_colors.items():
        if str(out.get(k, "")).lower() == str(sample_color).lower():
            idx = int(k)
            palette_key = str(palette or "").strip().lower()

            if palette_key in {"academic_landmark", "landmark_academic", "okabe_ito_landmark", "okabe-ito-landmark"}:
                alt = ACADEMIC_LANDMARK_COLORS[idx % len(ACADEMIC_LANDMARK_COLORS)]
            else:
                try:
                    cmap = plt.colormaps.get_cmap(palette)
                    value = ((idx + 0.5) % max(1, n)) / max(1, n)
                    alt = mcolors.to_hex(cmap(value), keep_alpha=False)
                except Exception:
                    alt = ACADEMIC_LANDMARK_COLORS[idx % len(ACADEMIC_LANDMARK_COLORS)]

            if alt.lower() == str(sample_color).lower():
                rgb = np.array(mcolors.to_rgb(sample_color)) * 0.55
                alt = mcolors.to_hex(tuple(rgb.clip(0, 1)), keep_alpha=False)

            out[k] = alt

    return out


# ==========================
# Loading, saving, merging, overrides
# ==========================
def deep_merge(
    base: Dict[str, Any],
    extra: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    out = deepcopy(base)

    if not extra:
        return out

    for k, v in dict(extra).items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            merged = dict(out[k])
            merged.update(_normalize_key_dict(v))
            out[k] = merged
        else:
            out[k] = deepcopy(v)

    return out


def load_visual_config(path: Optional[str]) -> Dict[str, Any]:
    from common.configuration import read_json
    return read_json(path) if path else {}


def save_visual_config(config: Mapping[str, Any], path: str) -> None:
    from common.configuration import write_json
    values = {key: deepcopy(value) for key, value in config.items() if key in SYSTEM_DEFAULTS}
    if config.get("render_style") == "high_contrast":
        values["render_style"] = "high_contrast"
    if config.get("panel_style") == "boxed":
        values["panel_style"] = "boxed"
    if config.get("landmark_trajectory_mode") == "lag":
        values["landmark_trajectory_mode"] = "lag"
        values["landmark_trajectory_lag"] = config.get("landmark_trajectory_lag", 5)
    if "wrong_color_by_class" in config:
        values["wrong_color_by_class"] = deepcopy(config["wrong_color_by_class"])
    write_json(path, values)


def _parse_value(text: str) -> Any:
    s = text.strip()

    if s.lower() in {"true", "false"}:
        return s.lower() == "true"

    if s.lower() in {"none", "null"}:
        return None

    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        return json.loads(s)

    try:
        if re.fullmatch(r"[-+]?\d+", s):
            return int(s)

        if re.fullmatch(r"[-+]?(\d+\.\d*|\d*\.\d+)([eE][-+]?\d+)?", s):
            return float(s)

    except Exception:
        pass

    return s


def parse_override_string(text: Optional[str]) -> Dict[str, Any]:
    """
    Parse compact overrides.

    Example:
        sample_point_size=1.2,landmark_point_size=90,class_colors.1=#D62728

    Nested dict syntax:
        class_colors.0=#4C78A8
        landmark_colors.0=#D62728
        class_name_map.0=cat
    """
    if not text:
        return {}

    result: Dict[str, Any] = {}
    parts = []
    current = []
    depth = 0

    for ch in text:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1

        if ch == "," and depth == 0:
            item = "".join(current).strip()

            if item:
                parts.append(item)

            current = []

        else:
            current.append(ch)

    item = "".join(current).strip()

    if item:
        parts.append(item)

    for part in parts:
        if "=" not in part:
            continue

        key, value = part.split("=", 1)
        key = key.strip()
        value = _parse_value(value)

        if "." in key:
            outer, inner = key.split(".", 1)
            result.setdefault(outer, {})[str(inner)] = value
        else:
            result[key] = value

    return result


# ==========================
# Build / validate / summarize
# ==========================
def build_visual_config(
    template: str = "default",
    dataset: Any = None,
    num_classes: Optional[int] = None,
    class_names: Optional[Mapping[Any, Any]] = None,
    user_config: Optional[Mapping[str, Any]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Priority:
        system defaults -> template -> inferred dataset class info
        -> user_config -> overrides
    """
    cfg = deep_merge(SYSTEM_DEFAULTS, get_template(template))

    if dataset is not None:
        inferred = infer_class_info(dataset, num_classes, class_names)
    else:
        n = int(num_classes or 2)
        inferred = {
            "num_classes": n,
            "class_name_map": {str(i): f"Class {i}" for i in range(n)},
        }

    cfg = deep_merge(cfg, inferred)
    n = int(cfg["num_classes"])

    sample_palette_name = cfg.get("sample_color_palette", "tab20")
    landmark_palette_name = cfg.get("landmark_color_palette", "tab20b")

    sample_default = generate_palette_colors(n, sample_palette_name)
    landmark_default = generate_palette_colors(n, landmark_palette_name)

    is_default_sample_palette = str(sample_palette_name or "").strip().lower() in {
        "academic",
        "okabe_ito",
        "okabe-ito",
        "colorblind",
    }
    is_default_landmark_palette = str(landmark_palette_name or "").strip().lower() in {
        "academic_landmark",
        "landmark_academic",
        "okabe_ito_landmark",
        "okabe-ito-landmark",
    }

    if is_default_sample_palette and n > ACADEMIC_COLOR_LIMIT:
        provided_sample_colors = _normalize_key_dict(cfg.get("class_colors"))
        provided_sample_colors.update(_normalize_key_dict((user_config or {}).get("class_colors")))
        provided_sample_colors.update(_normalize_key_dict((overrides or {}).get("class_colors")))
        missing_sample = [str(i) for i in range(ACADEMIC_COLOR_LIMIT, n) if str(i) not in provided_sample_colors]
        if missing_sample:
            raise ValueError(
                _vt('vis_err_default_sample_color_limit').format(missing=', '.join(missing_sample))
            )

    if is_default_landmark_palette and n > ACADEMIC_COLOR_LIMIT:
        provided_landmark_colors = _normalize_key_dict(cfg.get("landmark_colors"))
        provided_landmark_colors.update(_normalize_key_dict((user_config or {}).get("landmark_colors")))
        provided_landmark_colors.update(_normalize_key_dict((overrides or {}).get("landmark_colors")))
        missing_landmark = [str(i) for i in range(ACADEMIC_COLOR_LIMIT, n) if str(i) not in provided_landmark_colors]
        if missing_landmark:
            raise ValueError(
                _vt('vis_err_default_landmark_color_limit').format(missing=', '.join(missing_landmark))
            )

    landmark_default = ensure_distinct_landmark_colors(
        sample_default,
        landmark_default,
        landmark_palette_name,
    )

    cfg["class_colors"] = {
        **sample_default,
        **_normalize_key_dict(cfg.get("class_colors")),
    }

    cfg["landmark_colors"] = {
        **landmark_default,
        **_normalize_key_dict(cfg.get("landmark_colors")),
    }

    cfg = deep_merge(cfg, user_config)
    cfg = deep_merge(cfg, overrides)

    cfg["class_name_map"] = _normalize_key_dict(cfg.get("class_name_map"))
    cfg["class_colors"] = _normalize_key_dict(cfg.get("class_colors"))
    cfg["landmark_colors"] = _normalize_key_dict(cfg.get("landmark_colors"))

    for i in range(n):
        k = str(i)
        cfg["class_name_map"].setdefault(k, f"Class {i}")

        if k in sample_default:
            cfg["class_colors"].setdefault(k, sample_default[k])

        if k in landmark_default:
            cfg["landmark_colors"].setdefault(k, landmark_default[k])

    requested_language = (overrides or {}).get("language", (overrides or {}).get("lang"))
    cfg["language"] = requested_language or get_language()

    validate_visual_config(cfg)
    if requested_language is not None:
        set_visual_language(requested_language)
        cfg["language"] = get_language()
    return cfg


def validate_visual_config(cfg: Mapping[str, Any]) -> None:
    n = int(cfg.get("num_classes", 0))

    if n <= 0:
        raise ValueError(_vt('matrix_visual_num_classes_positive'))

    class_colors = _normalize_key_dict(cfg.get("class_colors"))
    landmark_colors = _normalize_key_dict(cfg.get("landmark_colors"))
    missing_class_colors = [str(i) for i in range(n) if str(i) not in class_colors]
    missing_landmark_colors = [str(i) for i in range(n) if str(i) not in landmark_colors]

    if missing_class_colors:
        raise ValueError(
            _vt('vis_err_missing_sample_colors').format(missing=', '.join(missing_class_colors))
        )

    if missing_landmark_colors:
        raise ValueError(
            _vt('vis_err_missing_landmark_colors').format(missing=', '.join(missing_landmark_colors))
        )

    for key in (
        "sample_alpha", "landmark_alpha", "wrong_alpha", "initial_sample_alpha",
        "landmark_trajectory_alpha", "landmark_trajectory_fade_alpha_scale",
    ):
        val = float(cfg.get(key, 1.0))

        if not (0.0 <= val <= 1.0):
            raise ValueError(_vt('matrix_visual_alpha_range').format(key=key))

    for key in (
        "sample_point_size",
        "landmark_point_size",
        "wrong_point_size",
        "dpi",
        "fps",
        "vis_interval",
        "landmark_trajectory_interval",
        "landmark_trajectory_linewidth",
    ):
        if float(cfg.get(key, 1)) <= 0:
            raise ValueError(_vt('matrix_visual_positive').format(key=key))

    try:
        trajectory_window = int(cfg.get("landmark_trajectory_window", 1) or 1)
    except Exception as exc:
        raise ValueError(_project_message('project_check_035')) from exc
    if trajectory_window < 1:
        raise ValueError(_project_message('project_check_035'))

    for key in ("landmark_trajectory_global_fade", "landmark_trajectory_rolling_fade"):
        if not isinstance(cfg.get(key, SYSTEM_DEFAULTS[key]), bool):
            raise ValueError(_vt('vis_err_trajectory_switch_boolean').format(key=key))
    for key in ("landmark_trajectory_global_fade_frames", "landmark_trajectory_rolling_frames"):
        value = cfg.get(key, SYSTEM_DEFAULTS[key])
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
            raise ValueError(_vt('vis_err_trajectory_switch_frames').format(key=key))

    fade_out = cfg.get("landmark_trajectory_fade_out")
    if isinstance(fade_out, str) and fade_out.strip().lower() in {"", "none", "null", "off", "false"}:
        fade_out = None
    if fade_out is not None:
        try:
            fade_out_value = float(fade_out)
        except Exception as exc:
            raise ValueError(_project_message('project_check_039')) from exc
        if fade_out_value < 0:
            raise ValueError(_project_message('project_check_039'))

    fade_basis = str(cfg.get("landmark_trajectory_fade_basis", "epoch") or "epoch").strip().lower()
    if fade_basis not in {"epoch", "time", "frame"}:
        raise ValueError(_project_message('project_check_036'))
    fade_rule = str(cfg.get("landmark_trajectory_fade_rule", "older_than") or "older_than").strip().lower().replace("-", "_")
    if fade_rule not in {"older_than", "before", "after", "linear"}:
        raise ValueError(_project_message('project_check_037'))
    if fade_rule == "linear" and fade_out is not None:
        if not np.isfinite(float(fade_out)):
            raise ValueError(_vt('vis_err_linear_fade_finite'))
        if fade_basis == "frame" and float(fade_out) != int(float(fade_out)):
            raise ValueError(_vt('vis_err_linear_fade_frame_integer'))
    fade_time_unit = str(cfg.get("landmark_trajectory_fade_time_unit", "seconds") or "seconds").strip().lower()
    if fade_time_unit not in {"second", "seconds", "sec", "secs", "s", "minute", "minutes", "min", "mins", "m"}:
        raise ValueError(_project_message('project_check_038'))

    for color_dict_name in ("class_colors", "landmark_colors"):
        for k, color in dict(cfg.get(color_dict_name, {})).items():
            try:
                mcolors.to_rgba(color)
            except Exception as e:
                raise ValueError(_vt('matrix_visual_invalid_color').format(
                    key=f'{color_dict_name}.{k}', color=color)) from e

    try:
        mcolors.to_rgba(cfg.get("initial_sample_color", "black"))
        mcolors.to_rgba(cfg.get("wrong_point_color", "black"))
    except Exception as e:
        raise ValueError(_vt('matrix_visual_invalid_default_color')) from e


def flatten_config_for_summary(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    ordered_keys = [
        "template",
        "num_classes",
        "vis_interval",
        "make_video",
        "only_final",

        "sample_point_size",
        "landmark_point_size",
        "wrong_point_size",
        "sample_marker",
        "landmark_marker",
        "wrong_marker",
        "landmark_linewidth",
        "show_landmark_trajectory",
        "landmark_trajectory_interval",
        "landmark_trajectory_window",
        "landmark_trajectory_alpha",
        "landmark_trajectory_linewidth",
        "landmark_trajectory_fade_out",
        "landmark_trajectory_fade_basis",
        "landmark_trajectory_fade_rule",
        "landmark_trajectory_fade_time_unit",
        "landmark_trajectory_fade_alpha_scale",
        "landmark_trajectory_global_fade",
        "landmark_trajectory_global_fade_frames",
        "landmark_trajectory_rolling_fade",
        "landmark_trajectory_rolling_frames",

        "sample_alpha",
        "landmark_alpha",
        "wrong_alpha",

        "initial_sample_color",
        "initial_sample_alpha",
        "draw_wrong_as_text",
        "wrong_font_scale",
        "wrong_point_color",

        "sample_color_palette",
        "landmark_color_palette",

        "show_class_legend",
        "show_landmark_legend",
        "legend_position",
        "legend_fontsize",
        "legend_marker_size",
        "max_legend_classes",

        "figsize",
        "dpi",
        "title",
        "show_title",
        "show_axes",
        "show_axes_ticks",
        "show_grid",
        "background_color",

        "fps",
        "video_name",
        "keep_frames",
        "ffmpeg_path",
    ]

    for key in ordered_keys:
        if key in cfg:
            out[key] = cfg.get(key)

    for i in range(int(cfg.get("num_classes", 0))):
        k = str(i)
        out[f"class_name_map.{k}"] = cfg.get("class_name_map", {}).get(k)
        out[f"class_colors.{k}"] = cfg.get("class_colors", {}).get(k)
        out[f"landmark_colors.{k}"] = cfg.get("landmark_colors", {}).get(k)

    skip = {
        "class_name_map",
        "class_colors",
        "landmark_colors",
        "enable_visualization",
        "language",
        "lang",
    }

    for key, value in cfg.items():
        if key not in out and key not in skip:
            out[key] = value

    return out


def format_value(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)

    return str(value)


def print_visual_config_summary(cfg: Mapping[str, Any]) -> None:
    flat = flatten_config_for_summary(cfg)

    key_title = _vt('vis_key')
    val_title = _vt('vis_value')

    key_width = max([display_width(key_title)] + [display_width(k) for k in flat.keys()])
    val_width = max([display_width(val_title)] + [display_width(format_value(v)) for v in flat.values()])

    key_width = max(key_width, 28)
    val_width = max(val_width, 20)

    total_width = key_width + val_width + 7

    print("\n" + "=" * total_width)
    print(pad_display(_vt("vis_summary_title"), total_width))
    print("=" * total_width)

    print(
        f"{pad_display(key_title, key_width)} | "
        f"{pad_display(val_title, val_width)}"
    )

    print("-" * total_width)

    for key, value in flat.items():
        print(
            f"{pad_display(key, key_width)} | "
            f"{pad_display(format_value(value), val_width)}"
        )

    print("=" * total_width)


# ==========================
# Preview rendering with simulated data
# ==========================
# ==========================
# Interactive helpers
# ==========================
def _select_template_interactively(
    current_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    templates = list_templates()

    print_heading(_vt('vis_builtin_templates'))

    names = list(templates.keys())

    name_width = max([display_width(name) for name in names] + [16])
    print_menu([
        *[(str(index), f"{pad_display(name, name_width)} {templates[name]}")
          for index, name in enumerate(names, 1)],
        _vt('matrix_prompt_nav'),
    ])

    while True:
        choice = _visual_config_input(_vt("vis_select_template").strip(), 'template',
                                      current=current_cfg.get('template', 'default'))

        if choice.lower() in {"b", "back"}:
            return dict(current_cfg)

        if not choice.isdigit() or not (1 <= int(choice) <= len(names)):
            print(_vt("vis_invalid_choice"))
            continue

        name = names[int(choice) - 1]

        new_cfg = build_visual_config(
            template=name,
            dataset=None,
            num_classes=current_cfg.get("num_classes", 3),
            class_names=current_cfg.get("class_name_map", {}),
            user_config={
                "enable_visualization": current_cfg.get("enable_visualization", True),
                "language": current_cfg.get("language", get_language()) or get_language(),
            },
            overrides={},
        )

        print(_vt("vis_template_selected").format(name))
        print_visual_config_summary(new_cfg)


        return new_cfg


def _load_user_template_interactively(
    current_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    path = _visual_config_input(_vt("vis_input_user_template"), 'template_file').strip("'\"")

    if not path:
        print(_vt("vis_empty_path"))
        return dict(current_cfg)

    if not os.path.exists(path):
        print(_vt("vis_file_not_exist").format(path))
        return dict(current_cfg)

    try:
        user_cfg = load_visual_config(path)

        template = path

        new_cfg = build_visual_config(
            template=template,
            dataset=None,
            num_classes=current_cfg.get("num_classes", 3),
            class_names=current_cfg.get("class_name_map", {}),
            user_config=current_cfg,
            overrides=user_cfg,
        )

        new_cfg["enable_visualization"] = current_cfg.get(
            "enable_visualization",
            True,
        )

        print(_vt("vis_user_template_loaded"))
        print_visual_config_summary(new_cfg)


        return new_cfg

    except Exception as e:
        print(_vt("vis_user_template_failed").format(format_exception(e) if get_language() == 'cn' else e))
        return dict(current_cfg)


def interactive_configure(
    base_cfg: Dict[str, Any],
) -> Dict[str, Any]:

    cfg = deepcopy(base_cfg)
    cfg.setdefault("enable_visualization", True)

    cfg["language"] = get_language()

    print_visual_config_summary(cfg)


    while True:
        print_heading(_vt('vis_menu_title'))
        print_menu([
            _vt('vis_menu_use_current'), _vt('vis_menu_edit'), _vt('vis_menu_save'),
            _vt('vis_menu_disable'), _vt('vis_menu_templates'), _vt('vis_menu_user_template'),
        ])
        print()

        choice = _visual_config_input(">> ", 'menu')

        if choice == "1":
            cfg["enable_visualization"] = True

            print(_vt("vis_use_current_done"))
            return cfg

        elif choice == "2":
            print("\n" + _vt('vis_edit_hint'))
            print(" sample_point_size=1.2,landmark_point_size=60,wrong_point_size=3")
            print(" class_colors.0=#4C78A8,landmark_colors.0=#D62728")
            print(" figsize=[16,9],dpi=260,show_grid=true,language=en")
            print(" language=en / language=cn")

            text = _visual_config_input("key=value >> ", 'parameters', config=cfg)

            if not text:
                print(_vt("vis_edit_empty"))
                continue

            try:
                overrides = parse_override_string(text)

                cfg = build_visual_config(
                    template=cfg.get("template", "default"),
                    dataset=None,
                    num_classes=cfg.get("num_classes", 3),
                    class_names=cfg.get("class_name_map", {}),
                    user_config=cfg,
                    overrides=overrides,
                )

                cfg["enable_visualization"] = True
                cfg.setdefault("language", cfg.get("lang", get_language()))

                if "language" in cfg:
                    set_visual_language(cfg["language"], TRANS_MAP)
                elif "lang" in cfg:
                    set_visual_language(cfg["lang"], TRANS_MAP)

                print(_vt("vis_edit_done"))
                print_visual_config_summary(cfg)


            except Exception as e:
                print(_vt("vis_edit_failed").format(format_exception(e) if get_language() == 'cn' else e))

        elif choice == "3":
            default_path = os.path.join(
                "visual_config_current.json",
            )

            path = _visual_config_input(
                f"{_vt('vis_save_path')} [{default_path}]: ", 'save_path',
                current=default_path,
            ).strip("'\"")

            if not path:
                path = default_path

            try:
                save_visual_config(cfg, path)

                print(_vt("vis_save_done").format(path))
                print(_vt("vis_save_current"))
                print_visual_config_summary(cfg)


            except Exception as e:
                print(_vt("vis_save_failed").format(format_exception(e) if get_language() == 'cn' else e))

        elif choice == "4":
            cfg["enable_visualization"] = False
            print(_vt("vis_disabled"))
            return cfg

        elif choice == "5":
            cfg = _select_template_interactively(cfg)

        elif choice == "6":
            cfg = _load_user_template_interactively(cfg)

        else:
            print(_vt('vis_invalid_choice'))


# ==========================
# CLI override extraction
# ==========================
def cli_overrides_from_args(args_or_cfg: Mapping[str, Any]) -> Dict[str, Any]:
    mapping = {
        "visInterval": "vis_interval",
        "visFps": "fps",
        "visVideoName": "video_name",
        "samplePointSize": "sample_point_size",
        "landmarkPointSize": "landmark_point_size",
        "wrongPointSize": "wrong_point_size",
        "showLandmarkTrajectory": "show_landmark_trajectory",
        "landmarkTrajectoryInterval": "landmark_trajectory_interval",
        "landmarkTrajectoryWindow": "landmark_trajectory_window",
        "landmarkTrajectoryAlpha": "landmark_trajectory_alpha",
        "landmarkTrajectoryLinewidth": "landmark_trajectory_linewidth",
        "landmarkTrajectoryFadeOut": "landmark_trajectory_fade_out",
        "landmarkTrajectoryFadeBasis": "landmark_trajectory_fade_basis",
        "landmarkTrajectoryFadeRule": "landmark_trajectory_fade_rule",
        "landmarkTrajectoryFadeTimeUnit": "landmark_trajectory_fade_time_unit",
        "landmarkTrajectoryFadeAlphaScale": "landmark_trajectory_fade_alpha_scale",
        "landmarkTrajectoryGlobalFade": "landmark_trajectory_global_fade",
        "landmarkTrajectoryGlobalFadeFrames": "landmark_trajectory_global_fade_frames",
        "landmarkTrajectoryRollingFade": "landmark_trajectory_rolling_fade",
        "landmarkTrajectoryRollingFrames": "landmark_trajectory_rolling_frames",
        "landmark_trajectory_global_fade": "landmark_trajectory_global_fade",
        "landmark_trajectory_global_fade_frames": "landmark_trajectory_global_fade_frames",
        "landmark_trajectory_rolling_fade": "landmark_trajectory_rolling_fade",
        "landmark_trajectory_rolling_frames": "landmark_trajectory_rolling_frames",
        "sampleAlpha": "sample_alpha",
        "landmarkAlpha": "landmark_alpha",
        "wrongAlpha": "wrong_alpha",
        "visDpi": "dpi",
        "visFigsize": "figsize",
        "sampleColorPalette": "sample_color_palette",
        "landmarkColorPalette": "landmark_color_palette",
        "classColors": "class_colors",
        "landmarkColors": "landmark_colors",
        "classNameMap": "class_name_map",
        "makeVideo": "make_video",
        "useLinuxTmpFrames": "use_linux_tmp_frames",
        "tmpFlushEveryNFrames": "tmp_flush_every_n_frames",
        "tmpFlushFreeRatio": "tmp_flush_free_ratio",
        "tmpFlushMinFreeGb": "tmp_flush_min_free_gb",
        "language": "language",
        "lang": "language",
    }

    out: Dict[str, Any] = {}

    for src, dst in mapping.items():
        val = args_or_cfg.get(src)

        if val is None:
            continue

        if src in {"classColors", "landmarkColors", "classNameMap"}:
            if isinstance(val, str):
                raw_val = val
                try:
                    val = json.loads(raw_val)
                except json.JSONDecodeError:
                    try:
                        val = ast.literal_eval(raw_val)
                    except Exception as e:
                        raise ValueError(
                            _vt("vis_err_invalid_dict_arg").format(
                                arg=src,
                                value=raw_val,
                                err=format_exception(e) if get_language() == 'cn' else e,
                            )
                        ) from e
            val = _normalize_key_dict(val)

        elif src == "visFigsize":
            if isinstance(val, str):
                val = [
                    float(x)
                    for x in re.split(r"[,xX ]+", val.strip())
                    if x
                ]

        out[dst] = val

    if args_or_cfg.get("visOverrides"):
        out = deep_merge(
            out,
            parse_override_string(args_or_cfg.get("visOverrides")),
        )

    return out
