#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Matrix visualization commands and guided settings.

Responsibilities
----------------
- Select templates, model states, data sources and rendering options.
- Dispatch figure rendering or video assembly to the shared visualizer.
"""

from __future__ import annotations


from common.cli_help import language as get_language, set_language as set_ui_language, t as _translate, register_messages, input_aliases, print_menu, print_heading, format_exception
import os
import sys
sys.dont_write_bytecode = True  # Keep runtime import caches out of the source tree.
import json
import re
import pickle
import argparse
import importlib.util
import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[3]
COMMON_CODE_DIR = PROJECT_ROOT / "src" / "common"
TRANSLATIONS_FILE = COMMON_CODE_DIR / "translations.json"


# ==========================
# Startup Loading Notice
# ==========================
# Show one translated progress message before optional visualization imports.
def _startup_loading_notice(key: str) -> None:
    if not any(value in sys.argv[1:] for value in ('-h', '--help', '-help')):
        print(_translate(key), flush=True)


_startup_loading_notice('matrix_visual_loading_required_libs')

import numpy as np
import torch

from common.models import matrix as repo
from common.datasets import dataset_process as dataProcess

# Historical dataset/model pickles still use the previous import names.
from common.cli_help import resolve_input_path
from common.configuration import register_pickle_modules, model_parameter_values
register_pickle_modules(dataProcess, repo)

from common.visualization.rendering import set_umap_language
from common.visualization.rendering import (
    LandmarkUMAPVisualizer,
    collect_predictions,
    create_umap_video,
)

from common.visualization.settings import (
    SYSTEM_DEFAULTS,
    build_visual_config,
    get_template,
    list_templates,
    save_visual_config,
    print_visual_config_summary,
    parse_override_string,
    cli_overrides_from_args,
    set_visual_language,
)


# ==========================
# Language
# ==========================
TRANS_MAP: Dict[str, Any] = {}


def load_trans(config_path: str | os.PathLike[str] = TRANSLATIONS_FILE) -> None:
    global TRANS_MAP

    try:
        if Path(config_path).resolve() == TRANSLATIONS_FILE.resolve():
            from common.cli_help import load_catalog
            cfg = load_catalog(config_path)
        else:
            with open(config_path, "r", encoding="utf-8-sig") as f:
                cfg = json.load(f)

        if isinstance(cfg.get("umap"), dict):
            merged = dict(cfg)
            merged.update(cfg["umap"])
            TRANS_MAP = merged
        else:
            TRANS_MAP = cfg

    except Exception:
        TRANS_MAP = {}


def set_language(lang=None) -> None:
    set_ui_language(lang)
    register_messages(TRANS_MAP)


def _t(key: str, fallback: Optional[str] = None) -> str:
    return _translate(key)



# ==========================
# Custom matrix kernel loading for saved models
# ==========================
def _clean_optional_path(value) -> str:
    text = str(value or "").strip().strip("'\"")
    if text.lower() in {"", "none", "null"}:
        return ""
    return text


def _module_name_for_custom_kernel(file_path: str) -> str:
    abs_path = os.path.abspath(file_path)
    digest = hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:12]
    base = os.path.splitext(os.path.basename(abs_path))[0]
    safe_base = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in base)
    return f"_lm_custom_kernel_{safe_base}_{digest}"


def load_custom_kernel_from_file(file_path: str, func_name: str):
    file_path = _clean_optional_path(file_path)
    func_name = str(func_name or "").strip()

    if not file_path:
        raise ValueError(_t('err_custom_kernel_file_required'))
    if not func_name:
        raise ValueError(_t('err_custom_kernel_func_required'))
    if not os.path.isfile(file_path):
        raise FileNotFoundError(_t('err_custom_kernel_file_not_found').format(path=file_path))
    if not file_path.lower().endswith(".py"):
        raise ValueError(_t('err_custom_kernel_file_ext').format(path=file_path))

    module_name = _module_name_for_custom_kernel(file_path)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(_t('err_custom_kernel_import_failed').format(path=file_path))

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    fn = getattr(module, func_name, None)
    if fn is None:
        raise AttributeError(_t('err_custom_kernel_func_not_found').format(func=func_name, path=file_path))
    if not callable(fn):
        raise TypeError(_t('err_custom_kernel_not_callable').format(func=func_name))
    return fn


def validate_custom_kernel_output(custom_kernel, kernel_kwargs, *, n_con: int, num_cls: int, chunk_l: int = 3):
    dtype = torch.float32
    x_continue = torch.randn(2, int(n_con), dtype=dtype)
    pos_chunk = torch.randn(2, int(num_cls), int(chunk_l), int(n_con), dtype=dtype)
    w_chunk = torch.ones(2, int(num_cls), int(chunk_l), int(n_con), dtype=dtype)
    with torch.no_grad():
        score = custom_kernel(x_continue, pos_chunk, w_chunk, **({} if kernel_kwargs is None else dict(kernel_kwargs)))
    expected = (2, int(num_cls), int(chunk_l))
    if not torch.is_tensor(score):
        raise TypeError(_t('err_custom_kernel_return_tensor'))
    if tuple(score.shape) != expected:
        raise ValueError(_t('err_custom_kernel_return_shape').format(shape=tuple(score.shape), expected=expected))
    if not torch.isfinite(score).all().item():
        raise ValueError(_t('err_custom_kernel_non_finite'))
    return True

# ==========================
# Terminal helpers
# ==========================
def clean_path(path: Any) -> str:
    return str(path or "").strip().strip("'\"")


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def print_box(title: str, width: int = 40) -> None:
    print_heading(title, max_width=width)


# ==========================
# Interactive Help and Input Navigation
# ==========================
# Help reads the same bilingual catalog as the original visualization UI and
# leaves the current restoration or export action unchanged.
def _visual_help(topic: str = "menu", *, name: str = "", current: Any = None,
                 kind: str = "") -> None:
    key = "matrix_visual_help_" + topic
    body = _t(key)
    if topic == "parameter":
        current_text = json.dumps(display_path(current), ensure_ascii=False, default=str)
        body = '\n'.join([
            _t('matrix_visual_parameter_name').format(name=name),
            _t('matrix_visual_parameter_type').format(kind=kind or _t('matrix_parameter_text_type')),
            _t('matrix_parameter_description').format(description=body),
            _t('matrix_parameter_current_value').format(value=current_text),
        ])
        if kind == _t('matrix_parameter_path_type'):
            body += '\n\n' + _t('matrix_parameter_current_location').format(path=str(Path.cwd().resolve()))
    print('\n┌' + '─' * 64)
    print('│ ' + (_t('matrix_visual_parameter_title').format(name=name) if topic == 'parameter'
                  else _t('matrix_visual_help_title')))
    print('├' + '─' * 64)
    print(body.rstrip())
    print('└' + '─' * 64 + '\n')


_VISUAL_PARAMETER_GROUPS = {
    'general': ('enable_visualization', 'language', 'template', 'vis_interval', 'make_video', 'only_final'),
    'points': ('sample_point_size', 'landmark_point_size', 'wrong_point_size',
               'sample_marker', 'landmark_marker', 'wrong_marker',
               'landmark_linewidth', 'sample_alpha', 'landmark_alpha',
               'wrong_alpha', 'initial_sample_color', 'initial_sample_alpha',
               'draw_wrong_as_text', 'wrong_font_scale', 'wrong_point_color'),
    'trajectory': ('show_landmark_trajectory', 'landmark_trajectory_interval',
                   'landmark_trajectory_window', 'landmark_trajectory_alpha',
                   'landmark_trajectory_linewidth', 'landmark_trajectory_fade_out',
                   'landmark_trajectory_fade_basis', 'landmark_trajectory_fade_rule',
                   'landmark_trajectory_fade_time_unit',
                   'landmark_trajectory_fade_alpha_scale',
                   'landmark_trajectory_global_fade',
                   'landmark_trajectory_global_fade_frames',
                   'landmark_trajectory_rolling_fade',
                   'landmark_trajectory_rolling_frames'),
    'classes': ('class_name_map', 'class_colors', 'landmark_colors',
                'sample_color_palette', 'landmark_color_palette',
                'show_class_legend', 'show_landmark_legend', 'legend_position',
                'legend_fontsize', 'legend_marker_size', 'max_legend_classes'),
    'figure': ('figsize', 'dpi', 'title', 'show_title', 'show_axes',
               'show_axes_ticks', 'show_grid', 'background_color'),
    'video': ('fps', 'video_name', 'keep_frames', 'ffmpeg_path',
              'use_linux_tmp_frames', 'tmp_flush_free_ratio',
              'tmp_flush_min_free_gb', 'tmp_flush_every_n_frames'),
}


def _visual_parameter_detail(name: str) -> None:
    value = SYSTEM_DEFAULTS[name]
    kind = _visual_system_kind(name, value)
    is_path = kind == 'path'
    kind_label = (_t('matrix_parameter_path_type') if is_path else _t('matrix_visual_type_' + kind))
    current_text = json.dumps(display_path(value), ensure_ascii=False, default=str)
    lines = [
        _t('matrix_visual_parameter_name').format(name=name),
        _t('matrix_visual_parameter_type').format(kind=kind_label),
        _t('matrix_parameter_description').format(description=_t('matrix_visual_param_' + name)),
        _t('matrix_parameter_current_value').format(value=current_text),
    ]
    if is_path:
        lines.extend(('', _t('matrix_parameter_current_location').format(path=str(Path.cwd().resolve()))))
    _visual_help_panel(_t('matrix_visual_parameter_title').format(name=name), '\n'.join(lines))


def _visual_system_kind(name: str, value: Any) -> str:
    is_path = name.endswith('_path')
    return ('path' if is_path else 'none' if value is None else
            'boolean' if isinstance(value, bool) else
            'integer' if isinstance(value, int) else
            'decimal' if isinstance(value, float) else
            'list' if isinstance(value, list) else
            'mapping' if isinstance(value, dict) else 'text')


def _visual_cli_parameter_detail(name: str, action: Any) -> None:
    """Show CLI-only settings in the same parameter-help format."""
    kind = _visual_cli_kind(name, action)
    is_path = kind == _t('matrix_parameter_path_type')
    current_text = json.dumps(action.default, ensure_ascii=False, default=str)
    lines = [
        _t('matrix_visual_parameter_name').format(name=name),
        _t('matrix_visual_parameter_type').format(kind=kind),
        _t('matrix_parameter_description').format(description=action.help or ''),
        _t('matrix_parameter_current_value').format(value=current_text),
    ]
    if action.choices:
        lines.append(_t('matrix_parameter_optional').format(values=' / '.join(map(str, action.choices))))
    lines.append(_t('matrix_visual_parameter_cli').format(flags=', '.join(action.option_strings)))
    if is_path:
        lines.extend(('', _t('matrix_parameter_current_location').format(path=str(Path.cwd().resolve()))))
    _visual_help_panel(_t('matrix_visual_parameter_title').format(name=name), '\n'.join(lines))


def _visual_cli_kind(name: str, action: Any) -> str:
    """Return the localized logical type for one visualization CLI option."""
    is_path = (name in {'model', 'paraDict', 'train', 'val', 'visual_config'} or
               name.lower().endswith(('file', 'dir', 'path')))
    return (_t('matrix_parameter_path_type') if is_path else
            _t('matrix_visual_type_integer') if action.type is int else
            _t('matrix_visual_type_decimal') if action.type is float else
            _t('matrix_visual_type_boolean') if (isinstance(action.default, bool) or
                                                  action.const is True or action.const is False) else
            _t('matrix_parameter_text_type'))


def _visual_parameter_rows(system_names: list[str], cli_names: list[str]) -> str:
    """Render category contents with current value, type, purpose, and CLI flag."""
    from common.cli_help import indent_help_text
    rows = []
    for name in system_names:
        value = SYSTEM_DEFAULTS[name]
        kind = _visual_system_kind(name, value)
        kind_label = (_t('matrix_parameter_path_type') if kind == 'path'
                      else _t('matrix_visual_type_' + kind))
        rows.append(f'- {name} = {json.dumps(display_path(value), ensure_ascii=False, default=str)}')
        rows.append(indent_help_text(_t('matrix_parameter_summary_type').format(
            kind=kind_label, description=_t('matrix_visual_param_' + name))))
        rows.append(indent_help_text(_t('matrix_parameter_summary_cli').format(
            flags=_t('matrix_data_help_interactive_only'))))
    actions = _visual_cli_actions()
    for name in cli_names:
        action = actions[name]
        rows.append(f'- {name} = {json.dumps(action.default, ensure_ascii=False, default=str)}')
        rows.append(indent_help_text(_t('matrix_parameter_summary_type').format(
            kind=_visual_cli_kind(name, action), description=action.help or '')))
        rows.append(indent_help_text(_t('matrix_parameter_summary_cli').format(
            flags=', '.join(action.option_strings))))
    return '\n'.join(rows)


def _visual_cli_actions() -> Dict[str, Any]:
    actions: Dict[str, Any] = {}
    parser = build_parser()
    for action in parser._actions:
        if action.option_strings and action.dest != 'help':
            actions[action.dest] = action
        if isinstance(action, argparse._SubParsersAction):
            for subparser in action.choices.values():
                for subaction in subparser._actions:
                    if subaction.option_strings and subaction.dest != 'help':
                        actions.setdefault(subaction.dest, subaction)
    return actions


def _visual_help_panel(title: str, body: str) -> None:
    from common.cli_help import print_help_panel
    print_help_panel(title, body)


def _visual_parameter_catalog() -> None:
    groups = (*_VISUAL_PARAMETER_GROUPS, 'cli')
    print_heading(_t('matrix_help_browse_parameters'))
    choices = ('all', *groups)
    menu_rows = []
    for index, group in enumerate(choices, 1):
        label = (_t('matrix_parameter_all') if group == 'all'
                 else _t('matrix_visual_group_' + group))
        menu_rows.append((str(index), label))
    menu_rows.append(_t('matrix_prompt_nav'))
    print_menu(menu_rows)
    while True:
        choice = _visual_input(_t('matrix_visual_select_prompt'), 'catalog').lower()
        if choice == 'b':
            return
        if choice.isdigit() and 1 <= int(choice) <= len(choices):
            group = choices[int(choice) - 1]
            system_names = (list(SYSTEM_DEFAULTS) if group == 'all' else
                            [] if group == 'cli' else list(_VISUAL_PARAMETER_GROUPS[group]))
            cli_names = (list(_visual_cli_actions()) if group in {'all', 'cli'} else [])
            title = (_t('matrix_parameter_all') if group == 'all'
                     else _t('matrix_visual_group_' + group))
            _visual_help_panel(title, _visual_parameter_rows(system_names, cli_names))
            return
        print(_t('unknown_choice'))


def _visual_parameter_query() -> None:
    while True:
        query = _visual_input(_t('matrix_visual_query_prompt'), 'query').strip().lower()
        if query == 'b':
            return
        if not query:
            continue
        exact = next((name for name in SYSTEM_DEFAULTS if name.lower() == query), None)
        if exact:
            _visual_parameter_detail(exact)
            return
        cli_actions = _visual_cli_actions()
        cli_exact = next((name for name, action in cli_actions.items()
                          if name.lower() == query or query in (flag.lower() for flag in action.option_strings)), None)
        if cli_exact:
            action = cli_actions[cli_exact]
            _visual_cli_parameter_detail(cli_exact, action)
            return
        matches = [name for name in SYSTEM_DEFAULTS
                   if query in name.lower() or query in _t('matrix_visual_param_' + name).lower()]
        cli_matches = [name for name, action in cli_actions.items()
                       if query in name.lower() or query in (action.help or '').lower() or
                       any(query in flag.lower() for flag in action.option_strings)]
        if not matches and not cli_matches:
            print(_t('matrix_visual_no_parameter_match'))
            continue
        if len(matches) == 1 and not cli_matches:
            _visual_parameter_detail(matches[0])
            return
        print(_t('matrix_parameter_matches_found').format(
            count=len(matches) + len(cli_matches)))
        for name in matches:
            print('- ' + name + ': ' + _t('matrix_visual_param_' + name))
        for name in cli_matches:
            print('- ' + name + ': ' + (cli_actions[name].help or ''))
        print(_t('matrix_parameter_query_exact'))
        return


def _show_visual_usage_help() -> None:
    while True:
        print_heading(_t('matrix_visual_usage_help'))
        common = [
            'matrix_visual_help_question_features', 'matrix_visual_help_question_templates',
            'matrix_visual_help_question_figure', 'matrix_visual_help_question_video',
            'matrix_help_commands', 'matrix_help_cli',
        ]
        print(_t('matrix_help_common_problems'))
        print_menu([(str(index), _t(key)) for index, key in enumerate(common, 1)])
        print('\n' + _t('matrix_help_parameter_section'))
        print_menu(' [7] ' + _t('matrix_help_browse_parameters'))
        print_menu(' [8] ' + _t('matrix_help_query_parameters'))
        print_menu(_t('matrix_prompt_nav'))
        choice = _visual_input(_t('matrix_visual_select_prompt'), 'menu').lower()
        if choice == 'b':
            return
        if choice in {'1', '2', '3', '4', '5', '6'}:
            if choice == '6':
                from common.cli_help import browse
                browse('src/visualize.py', get_language())
                continue
            else:
                body = _t('matrix_visual_usage_topic_' + choice)
            _visual_help_panel(_t('matrix_visual_usage_help'), body)
        elif choice == '7':
            _visual_parameter_catalog()
        elif choice == '8':
            _visual_parameter_query()
        else:
            print(_t('unknown_choice'))


def _visual_input(prompt: str, topic: str = "parameter", *, name: str = "",
                  current: Any = None, kind: str = "") -> str:
    while True:
        value = input(prompt).strip()
        if value == '?':
            _visual_help(topic, name=name, current=current, kind=kind)
            continue
        return value


class _VisualBack(Exception):
    """Return from a visualization input to the main menu."""


def pause() -> None:
    input(_t('press_enter_to_continue'))


def ask(prompt: str, default: Optional[Any] = None, required: bool = False,
        kind: str = "") -> str:
    print_menu(_t('matrix_prompt_nav'))
    while True:
        if default is None:
            text = _visual_input(f"{prompt}: ", "parameter", name=prompt,
                                 current=default, kind=kind)
        else:
            text = _visual_input(f"{prompt} [{display_path(default)}]: ", "parameter", name=prompt,
                                 current=default, kind=kind)
            if text == "":
                text = str(default)

        text = clean_path(text)
        if text.lower() == 'b':
            raise _VisualBack

        if required and not text:
            print(_t('err_required'))
            continue

        return display_path(text) if kind == _t('matrix_parameter_path_type') else text


def ask_file(
    prompt: str,
    default: Optional[Any] = None,
    required: bool = True,
) -> Optional[str]:
    while True:
        path = ask(prompt, default=default, required=required,
                   kind=_t('matrix_parameter_path_type'))

        if not path and not required:
            return None

        if os.path.isfile(path):
            return path

        print(_t('err_file_not_exist').format(path))


def ask_dir(
    prompt: str,
    default: Optional[Any] = None,
    required: bool = True,
) -> Optional[str]:
    while True:
        path = ask(prompt, default=default, required=required,
                   kind=_t('matrix_parameter_path_type'))

        if not path and not required:
            return None

        if os.path.isdir(path):
            return path

        print(_t('err_dir_not_exist').format(path))


def ask_int(
    prompt: str,
    default: Optional[Any] = None,
    required: bool = False,
) -> Optional[int]:
    while True:
        text = ask(prompt, default=default, required=required,
                   kind=_t('matrix_visual_type_integer'))

        if text == "":
            return None

        try:
            return int(text)
        except ValueError:
            print(_t('err_int'))


def ask_float(
    prompt: str,
    default: Optional[Any] = None,
    required: bool = False,
) -> Optional[float]:
    while True:
        text = ask(prompt, default=default, required=required,
                   kind=_t('matrix_visual_type_decimal'))

        if text == "":
            return None

        try:
            return float(text)
        except ValueError:
            print(_t('err_number'))


def parse_yes_no(text: str, default: bool = False) -> bool:
    text = str(text or "").strip().lower()

    if text == "":
        return bool(default)

    return text in input_aliases('input_umap_cli_1_t_true_y_yes')


def _parse_bool_value(value):
    if isinstance(value, bool):
        return True, value

    if isinstance(value, (int, float)):
        return True, bool(value)

    if isinstance(value, str):
        s = value.strip().lower()

        if s in input_aliases('input_umap_cli_1_t_true_y_yes'):
            return True, True

        if s in input_aliases('input_umap_cli_0_f_false_n_no'):
            return True, False

    return False, None


def detect_dataset_bool_attr(dataset, attr_names):
    """
    Detect boolean-like attribute from dataset.

    Returns:
        detected: bool
        value: bool | None
        attr_name: str | None
    """
    for name in attr_names:
        if hasattr(dataset, name):
            raw_value = getattr(dataset, name)
            ok, value = _parse_bool_value(raw_value)

            if ok:
                return True, bool(value), name

    return False, None, None


def resolve_apply_log1p_from_dataset(
    train_ds,
    args,
    interactive: bool = False,
) -> bool:
    """
    Resolve apply_log1p for restore visualization.

    Priority:
      1. Explicit command-line / args setting
      2. Detect from train.pt dataset object
      3. If interactive and not detected, ask user
      4. If non-interactive and not detected, default False
    """
    explicit = getattr(args, "applyLog1p", None)

    if explicit is not None:
        return bool(explicit)

    detected, value, attr_name = detect_dataset_bool_attr(
        train_ds,
        [
            "applyLog1p",
            "apply_log1p",
            "useLog1p",
            "use_log1p",
            "log1p",
            "log1p_applied",
            "applied_log1p",
        ],
    )

    if detected:
        return bool(value)

    if interactive:
        ans = ask(
            _t('ask_apply_log1p_manual'),
            default="n",
            required=False,
        )

        return parse_yes_no(ans, default=False)

    print(
        _t('umap_detect_log1p_unknown_default_false')
    )

    return False


# ==========================
# Template helpers
# ==========================
def show_adjustable_template_keys() -> None:
    print_box(_t('custom_template_keys'), 78)

    skip = {
        "enable_visualization",
        "language",
        "lang",
        "class_name_map",
        "class_colors",
        "landmark_colors",
    }

    for key, value in SYSTEM_DEFAULTS.items():
        if key in skip:
            continue

        print(f"  {key:<28} {_t('matrix_visual_default_label')} = {json.dumps(value, ensure_ascii=False)}")

    print("\n" + _t('custom_template_nested_keys'))
    print("  class_name_map.0=Class 0")
    print("  class_colors.0=#1f77b4")
    print("  landmark_colors.0=#393b79")

    print(
        "\n"
        + _t('custom_template_example')
    )


def show_templates_once():
    from common.visualization.settings import list_templates
    templates = list_templates()
    names = list(templates)
    print_menu([(str(i), name + ': ' + templates[name]) for i,name in enumerate(names,1)])
    return names


def choose_builtin_template(default="default", num_classes=2):
    while True:
        names = show_templates_once()
        print_menu(_t('matrix_prompt_nav'))
        choice = _visual_input(_t('choice_prompt'), 'menu').lower()
        if choice in {'b','back'}: return None
        if not choice and default: return default
        if choice.isdigit() and 1 <= int(choice) <= len(names): return names[int(choice)-1]
        print(_t('unknown_choice'))


def template_export_interactive() -> None:
    template = choose_builtin_template(
        default="default",
        num_classes=2,
    )

    if template is None:
        return

    output = ask(
        _t('ask_output_json'),
        default=f"./visual_config_{Path(template).stem}.json",
        kind=_t('matrix_parameter_path_type'),
    )

    cfg = build_visual_config(
        template=template,
        dataset=None,
        num_classes=2,
        class_names=None,
        user_config={},
        overrides={"language": get_language()},
    )

    cfg["enable_visualization"] = True
    cfg["language"] = get_language()

    save_visual_config(cfg, output)

    print(
        _t('vis_save_done').format(output)
    )


def template_custom_interactive() -> None:
    num_classes = ask_int(_t('ask_num_classes'), default=2) or 2

    print("\n" + _t('custom_template_base'))

    base_template = choose_builtin_template(
        default="default",
        num_classes=num_classes,
    )

    if base_template is None:
        return

    show_adjustable_template_keys()

    text = _visual_input(
        "\n"
        + _t('custom_template_input'), "template_parameters"
    )

    overrides = parse_override_string(text)
    overrides["language"] = get_language()

    cfg = build_visual_config(
        template=base_template,
        dataset=None,
        num_classes=num_classes,
        class_names=None,
        user_config={},
        overrides=overrides,
    )

    cfg["enable_visualization"] = True
    cfg["language"] = get_language()

    save_ans = _visual_input(
        _t('custom_template_save_ask'),
        "template").lower()

    if save_ans in {"y", "yes", "1", "true"}:
        output = ask(
            _t('ask_output_json'),
            default="./my_visual_template.json",
            kind=_t('matrix_parameter_path_type'),
        )

        save_visual_config(cfg, output)

        print(
            _t('vis_save_done').format(output)
        )


def template_management_menu() -> None:
    while True:
        print_box(_t('template_management'))

        print_menu(_t('template_menu_export'))
        print_menu(_t('template_menu_custom'))
        print_menu(_t('matrix_prompt_nav'))
        print("═" * 45)

        choice = _visual_input(_t('choice_prompt'), "template").lower()

        if choice == "1":
            template_export_interactive()
            continue

        if choice == "2":
            template_custom_interactive()
            continue

        if choice in {"b", "back"}:
            return

        print(_t('unknown_choice'))


# ==========================
# Data/model helpers for state restore
# ==========================
def safe_torch_load(
    path: str,
    map_location: str = "cpu",
    weights_only: bool = False,
):
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=weights_only,
        )
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_dataset(path: str, label_mapping=None):
    path = resolve_input_path(clean_path(path))

    dataset = dataProcess.load_dataset(path)
    if label_mapping is not None:
        dataProcess.align_classification_labels(dataset, label_mapping)
    return dataset


def make_loader(dataset, batch_size: int = 32, shuffle: bool = False):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
    )


def resolve_device(device_text: str) -> str:
    from common.execution_device import select_device
    return str(select_device(device_text))



def resolve_dtype(dtype_text: str):
    dtype_text = str(dtype_text or "float32").strip().lower()

    if dtype_text in {"float16", "fp16", "half"}:
        return torch.float16

    if dtype_text in {"float64", "double"}:
        return torch.float64

    return torch.float32


def resolve_class_info(dataset):
    if hasattr(dataset, "y"):
        labels = np.asarray(dataset.y)
        num_cls = int(len(np.unique(labels)))
    else:
        labels = []

        for i in range(len(dataset)):
            y = dataset[i][1]
            labels.append(int(y.item() if hasattr(y, "item") else y))

        num_cls = int(len(set(labels)))

    if hasattr(dataset, "label_mapping"):
        class_names = dict(dataset.label_mapping)
    else:
        class_names = {i: f"Class {i}" for i in range(num_cls)}

    for i in range(num_cls):
        class_names.setdefault(i, f"Class {i}")
        class_names.setdefault(str(i), class_names.get(i, f"Class {i}"))

    return num_cls, class_names


def infer_feature_info(dataset, para_dict):
    if hasattr(dataset, "x"):
        fea_len = int(dataset.x.shape[1])
    else:
        fea_len = int(dataset[0][0].shape[0])

    discrete_num_list = para_dict.get("discreteNumList", []) or []
    n_dis = len(discrete_num_list)
    n_con = int(fea_len - n_dis)

    return fea_len, n_con, discrete_num_list


def normalize_state_dict_keys(state_dict):
    if not isinstance(state_dict, dict):
        return state_dict

    new_state_dict = {}

    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]

        new_state_dict[k] = v

    return new_state_dict


def infer_num_classes_from_state_dict(state_dict) -> Optional[int]:
    for key in ("pos_weight", "w_weight", "vote_weight"):
        if key in state_dict and torch.is_tensor(state_dict[key]):
            tensor = state_dict[key]

            if tensor.ndim >= 2:
                return int(tensor.shape[1])

    return None


def build_current_model(
    para_dict,
    train_dataset,
    model_mode: str = "dense",
    num_cls_override=None,
):
    if num_cls_override is not None:
        num_cls = int(num_cls_override)
    else:
        num_cls, _ = resolve_class_info(train_dataset)

    _, n_con, discrete_num_list = infer_feature_info(train_dataset, para_dict)

    model_mode = str(model_mode or "dense").strip().lower()

    kernel = str(para_dict.get("kernel", "rbf") or "rbf").strip().lower()
    custom_kernel = None
    if kernel == "custom":
        custom_file = para_dict.get("custom_kernel_file", para_dict.get("customKernelFile", ""))
        custom_func = para_dict.get("custom_kernel_func", para_dict.get("customKernelFunc", "custom_kernel"))
        custom_kernel = load_custom_kernel_from_file(custom_file, custom_func)
        validate_custom_kernel_output(
            custom_kernel,
            para_dict.get("kernel_kwargs", {}),
            n_con=n_con,
            num_cls=num_cls,
        )

    if model_mode == "sparse":
        model_kwargs = dict(para_dict)
        model_kwargs.pop("custom_kernel_file", None)
        model_kwargs.pop("custom_kernel_func", None)
        model_kwargs.pop("customKernelFile", None)
        model_kwargs.pop("customKernelFunc", None)
        model_kwargs["custom_kernel"] = custom_kernel
        model = repo.ClsModelLandMarkSparseOffload(
            **model_kwargs,
        )
        return model, num_cls, n_con

    model = repo.ClsModelLandMarkDense(
        feaLen=n_con,
        numCls=num_cls,
        discreteNumList=discrete_num_list,
        numLM=para_dict.get("numLM"),
        discreteMask=para_dict.get("discreteMask"),
        continueMask=para_dict.get("continueMask"),
        w_per_feature=para_dict.get("w_per_feature", True),
        vote_per_comb=para_dict.get("vote_per_comb", True),
        kernel=para_dict.get("kernel", "rbf"),
        kernel_kwargs=para_dict.get("kernel_kwargs", {}),
        custom_kernel=custom_kernel,

        elastic_global_lam=para_dict.get("elastic_global_lam", 0.0),
        elastic_global_alpha=para_dict.get("elastic_global_alpha", 0.5),

        elastic_pos_lam=para_dict.get("elastic_pos_lam"),
        elastic_pos_alpha=para_dict.get("elastic_pos_alpha"),

        elastic_w_lam=para_dict.get("elastic_w_lam"),
        elastic_w_alpha=para_dict.get("elastic_w_alpha"),

        elastic_vote_lam=para_dict.get("elastic_vote_lam"),
        elastic_vote_alpha=para_dict.get("elastic_vote_alpha"),
    )

    return model, num_cls, n_con


def load_current_model(
    model_path,
    para_dict_path,
    train_dataset,
    model_mode: str = "dense",
    device: str = "auto",
    dtype=torch.float32,
    num_cls_override=None,
):
    para_dict = model_parameter_values(para_dict_path)

    raw_state_dict = safe_torch_load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )

    state_dict = normalize_state_dict_keys(raw_state_dict)

    # Recover the class count from training data to preserve label semantics.
    final_num_cls = int(num_cls_override) if num_cls_override is not None else None

    model, num_cls, n_con = build_current_model(
        para_dict=para_dict,
        train_dataset=train_dataset,
        model_mode=model_mode,
        num_cls_override=final_num_cls,
    )

    model.load_state_dict(state_dict, strict=True)

    device = resolve_device(device)
    model = model.to(dtype=dtype).to(device)
    model.eval()

    return model, para_dict, num_cls, n_con


def build_visual_cfg(args, train_dataset, num_cls, class_names):
    from common.configuration import resolve_visual_options

    selected = resolve_visual_options(args)
    template = str(selected[0]) if selected else args.template
    overrides = {"language": get_language()}
    overrides.update(cli_overrides_from_args(vars(args)))
    cfg = build_visual_config(
        template=template,
        dataset=train_dataset,
        num_classes=num_cls,
        class_names=class_names,
        user_config={},
        overrides=overrides,
    )
    cfg["enable_visualization"] = True
    cfg["language"] = get_language()
    return cfg


# ==========================
# Restore state figure
# ==========================
def _visualization_enabled(args):
    from common.configuration import resolve_visual_options

    preset = resolve_visual_options(args)
    if preset and not preset[1]['parameters'].get('enable_visualization', True):
        print(_t('matrix_visual_disabled'))
        return False
    return True


def _resolve_render_output(args, names):
    """Check only image paths produced by the selected model states."""
    from common.configuration import resolve_visual_options
    from common.output_paths import default_stage_output, resolve_output_directory
    from common.visualization.layout import umap_frame_path
    selected = resolve_visual_options(args)
    settings = selected[1]['parameters'] if selected else get_template(args.template)
    prefix = settings.get('frame_prefix', 'umap_epoch_')
    root = Path(args.outputDir or default_stage_output(Path(args.paraDict).parent,
                                                       'visualization_export')).resolve()
    def targets():
        for name in names() if callable(names) else names:
            yield umap_frame_path(root, name, prefix, create=False).relative_to(root).as_posix()
    args.outputDir = relative_path(resolve_output_directory(root, targets, stage='visualize'))


def render_one(args):
    if not _visualization_enabled(args):
        return None
    if not getattr(args, '_output_checked', False):
        _resolve_render_output(args, [getattr(args, 'name', 'current')])
    from common.configuration import load_model_parameters
    label_mapping = load_model_parameters(args.paraDict).get('evaluation_metadata', {}).get('label_mapping')
    train_ds = load_dataset(args.train, label_mapping)
    val_ds = load_dataset(args.val, label_mapping)

    dataset_num_cls, class_names = resolve_class_info(train_ds)

    dtype = resolve_dtype(args.dtype)
    device = resolve_device(args.device)

    # ==========================
    # 1. Load paraDict
    # ==========================
    para_dict = model_parameter_values(args.paraDict)

    # ==========================
    # 2. Build base model without checkpoint.
    #    This is used to reproduce the training-time sample UMAP basis.
    # ==========================
    base_model, _, _ = build_current_model(
        para_dict=para_dict,
        train_dataset=train_ds,
        model_mode=args.modelMode,
        num_cls_override=dataset_num_cls,
    )

    base_model = base_model.to(dtype=dtype).to(device)
    base_model.eval()

    # ==========================
    # 3. Build checkpoint model.
    #    This is used for predictions and current landmark positions.
    # ==========================
    ckpt_model, _, _, _ = load_current_model(
        model_path=args.model,
        para_dict_path=args.paraDict,
        train_dataset=train_ds,
        model_mode=args.modelMode,
        device=device,
        dtype=dtype,
        num_cls_override=dataset_num_cls,
    )

    ckpt_model.eval()

    num_cls = dataset_num_cls

    visual_cfg = build_visual_cfg(
        args=args,
        train_dataset=train_ds,
        num_cls=num_cls,
        class_names=class_names,
    )

    # Fit on samples by default; include landmarks only when explicitly asked.
    visual_cfg["fit_landmarks_with_samples"] = bool(
        getattr(args, "fitLandmarksWithSamples", False)
    )

    if visual_cfg["fit_landmarks_with_samples"]:
        print(
            _t('umap_warn_fit_landmarks_with_samples')
        )

    ensure_dir(args.outputDir)

    tr_dl = make_loader(train_ds, batch_size=args.batchSize, shuffle=False)
    va_dl = make_loader(val_ds, batch_size=args.batchSize, shuffle=False)

    # ==========================
    # 4. Resolve inverse transform options.
    # ==========================
    interactive = bool(getattr(args, "interactive", False))

    apply_log1p = resolve_apply_log1p_from_dataset(
        train_ds=train_ds,
        args=args,
        interactive=interactive,
    )

    apply_zscore = bool(getattr(args, "applyZscore", False))

    print(
        _t('umap_restore_base_model_notice')
    )

    print(
        _t('umap_restore_ckpt_model_notice')
    )

    visualizer = LandmarkUMAPVisualizer(
        num_classes=num_cls,
        output_dir=args.outputDir,
        class_names=class_names,
        model_mode=args.modelMode,
        random_state=args.randomState,
        apply_log1p=apply_log1p,
        apply_zscore=apply_zscore,
        visual_config=visual_cfg,
    )

    # ==========================
    # 5. Use base_model to compute sample UMAP coordinates.
    # ==========================
    visualizer.precompute_sample_umap(
        model=base_model,
        train_dl=tr_dl,
        val_dl=va_dl,
        device=device,
        dtype=dtype,
    )

    if visual_cfg.get("show_landmark_trajectory", False):
        visualizer._record_landmark_trajectory(
            visualizer.init_lm_xy, epoch=0, force=True
        )

    # ==========================
    # 6. Use checkpoint model for predictions and landmarks.
    # ==========================
    train_pred = collect_predictions(ckpt_model, tr_dl, dtype, device)
    val_pred = collect_predictions(ckpt_model, va_dl, dtype, device)

    out_path = visualizer.draw_final(
        model=ckpt_model,
        train_pred=train_pred,
        val_pred=val_pred,
        name=args.name or "current",
    )
    out_path = str(Path(visualizer.output_dir) / Path(out_path).relative_to(visualizer.frame_dir))
    visualizer.finalize_frame_storage()
    print(_t('done') + f": {display_path(out_path)}")

    return out_path


def _trajectory_requested(args) -> bool:
    """Return whether a multi-checkpoint render needs shared trajectory state."""
    explicit = getattr(args, "showLandmarkTrajectory", None)
    if explicit is not None:
        return bool(explicit)
    from common.configuration import resolve_visual_options

    selected = resolve_visual_options(args)
    if selected:
        return bool(selected[1]['parameters'].get('show_landmark_trajectory', False))
    return bool(get_template(getattr(args, 'template', 'default')).get('show_landmark_trajectory', False))


def _render_many_with_trajectory(args, selected):
    """Render checkpoints against one UMAP basis and one trajectory history."""
    from common.configuration import load_model_parameters
    label_mapping = load_model_parameters(args.paraDict).get('evaluation_metadata', {}).get('label_mapping')
    train_dataset = load_dataset(args.train, label_mapping)
    validation_dataset = load_dataset(args.val, label_mapping)
    class_count, class_names = resolve_class_info(train_dataset)
    dtype = resolve_dtype(args.dtype)
    device = resolve_device(args.device)
    initial_path = selected[0] if Path(selected[0]).name == 'epoch_init.pt' else None
    if initial_path is not None:
        base_model, _, _, _ = load_current_model(
            model_path=initial_path,
            para_dict_path=args.paraDict,
            train_dataset=train_dataset,
            model_mode=args.modelMode,
            device=device,
            dtype=dtype,
            num_cls_override=class_count,
        )
    else:
        parameter_dictionary = model_parameter_values(args.paraDict)
        base_model, _, _ = build_current_model(
            para_dict=parameter_dictionary,
            train_dataset=train_dataset,
            model_mode=args.modelMode,
            num_cls_override=class_count,
        )
        base_model = base_model.to(dtype=dtype).to(device)
        base_model.eval()
    visual_config = build_visual_cfg(args, train_dataset, class_count, class_names)
    visual_config["fit_landmarks_with_samples"] = bool(
        getattr(args, "fitLandmarksWithSamples", False)
    )
    ensure_dir(args.outputDir)
    train_loader = make_loader(train_dataset, batch_size=args.batchSize, shuffle=False)
    validation_loader = make_loader(validation_dataset, batch_size=args.batchSize, shuffle=False)
    apply_log1p = resolve_apply_log1p_from_dataset(
        train_ds=train_dataset,
        args=args,
        interactive=bool(getattr(args, "interactive", False)),
    )
    apply_zscore = bool(getattr(args, "applyZscore", False))
    visualizer = LandmarkUMAPVisualizer(
        num_classes=class_count,
        output_dir=args.outputDir,
        class_names=class_names,
        model_mode=args.modelMode,
        random_state=args.randomState,
        apply_log1p=apply_log1p,
        apply_zscore=apply_zscore,
        visual_config=visual_config,
    )
    visualizer.precompute_sample_umap(
        model=base_model,
        train_dl=train_loader,
        val_dl=validation_loader,
        device=device,
        dtype=dtype,
    )

    layout_landmarks = None
    if visual_config.get("auto_layout", False):
        layout_landmarks = {}
        print(_t('umap_msg_extract_landmarks'), flush=True)
        for index, path in enumerate(selected, 1):
            progress_interval = max(1, (len(selected) + 999) // 1000)
            if index == 1 or index == len(selected) or index % progress_interval == 0:
                print(f"[{index}/{len(selected)}] {path}", flush=True)
            layout_model = None
            try:
                if path == initial_path:
                    landmark_xy = visualizer.init_lm_xy
                else:
                    layout_model, _, _, _ = load_current_model(
                        model_path=path,
                        para_dict_path=args.paraDict,
                        train_dataset=train_dataset,
                        model_mode=args.modelMode,
                        device=device,
                        dtype=dtype,
                        num_cls_override=class_count,
                    )
                    layout_model.eval()
                    landmark_xy = visualizer.transform_landmarks(layout_model)
                if not np.isfinite(landmark_xy).all():
                    raise ValueError(_t('matrix_umap_coordinates_unavailable'))
                layout_landmarks[path] = np.array(landmark_xy, copy=True)
            except Exception as exc:
                if path == initial_path:
                    raise
                print(_t('error') + f": {path}")
                print(format_exception(exc))
            finally:
                del layout_model
        visualizer.prepare_layout(layout_landmarks.values())

    from common.visualization.files import RenderedFiles
    outputs = RenderedFiles()
    for index, path in enumerate(selected, 1):
        if layout_landmarks is not None and path not in layout_landmarks:
            continue
        progress_interval = max(1, (len(selected) + 999) // 1000)
        if index == 1 or index == len(selected) or index % progress_interval == 0:
            print("\n" + "-" * 70)
            print(f"[{index}/{len(selected)}] {path}")
            print("-" * 70)
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            if path == initial_path:
                output = visualizer.draw_epoch0()
            else:
                checkpoint_model, _, _, _ = load_current_model(
                    model_path=path,
                    para_dict_path=args.paraDict,
                    train_dataset=train_dataset,
                    model_mode=args.modelMode,
                    device=device,
                    dtype=dtype,
                    num_cls_override=class_count,
                )
                checkpoint_model.eval()
                train_prediction = collect_predictions(checkpoint_model, train_loader, dtype, device)
                validation_prediction = collect_predictions(
                    checkpoint_model, validation_loader, dtype, device
                )
                match = re.fullmatch(r"checkpoint_epoch_(\d+)", name)
                layout_options = ({} if layout_landmarks is None
                                  else {"landmark_xy": layout_landmarks[path]})
                output = visualizer.draw_epoch(
                    epoch=int(match.group(1)) if match else name,
                    model=checkpoint_model,
                    train_pred=train_prediction,
                    val_pred=validation_prediction,
                    **layout_options,
                )
            output = str(Path(visualizer.output_dir) / Path(output).relative_to(visualizer.frame_dir))
            print(_t('done') + f": {display_path(output)}")
            outputs.append(output)
        except Exception as exc:
            if path == initial_path:
                raise
            print(_t('error') + f": {path}")
            print(format_exception(exc))
    visualizer.finalize_frame_storage()
    return outputs


def render_many(args):
    if not _visualization_enabled(args):
        return []
    model_dir = clean_path(args.modelDir)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(model_dir)

    from common.configuration import resolve_visual_options
    from common.visualization.files import OrderedDirectoryFiles, RenderedFiles
    preset = resolve_visual_options(args)
    preset_interval = preset[1]['parameters'].get('vis_interval', 1) if preset else get_template(args.template).get('vis_interval', 1)
    auto_layout = bool((preset[1]['parameters'] if preset else get_template(args.template)).get('auto_layout', False))
    interval = max(1, int(args.visInterval if args.visInterval is not None else preset_interval))
    with OrderedDirectoryFiles(model_dir, interval=interval) as selected:
        if not selected:
            raise FileNotFoundError(_t('err_no_model_files'))
        def frame_names():
            for path in selected:
                name = Path(path).stem
                match = re.fullmatch(r'checkpoint_epoch_(\d+)', name)
                yield 'init' if name == 'epoch_init' else str(int(match.group(1))) if match else name
        _resolve_render_output(args, frame_names)
        args._output_checked = True
        print(_t('render_found_models') + f": {selected.count}")
        print(_t('render_selected_models') + f": {len(selected)}")
        if (Path(selected[0]).name == 'epoch_init.pt'
                or len(selected) >= 1000 or _trajectory_requested(args) or auto_layout):
            return _render_many_with_trajectory(args, selected)

        outputs = RenderedFiles()
        for index, path in enumerate(selected, 1):
            print("\n" + "-" * 70)
            print(f"[{index}/{len(selected)}] {path}")
            print("-" * 70)
            local_args = argparse.Namespace(**vars(args))
            local_args.model = path
            local_args.name = os.path.splitext(os.path.basename(path))[0]
            match = re.fullmatch(r"checkpoint_epoch_(\d+)", local_args.name)
            if match:
                local_args.name = str(int(match.group(1)))
            try:
                outputs.append(render_one(local_args))
            except Exception as exc:
                print(_t('error') + f": {path}")
                print(format_exception(exc))
        return outputs


def choose_visual_template_for_restore():
    while True:
        print_box(_t('choose_template_mode'))

        print_menu(_t('restore_template_builtin'))
        print_menu(_t('restore_template_custom_json'))
        print_menu(_t('matrix_prompt_nav'))
        print("═" * 45)

        choice = _visual_input(_t('choice_prompt'), "restore").lower()

        if choice == "1" or choice == "":
            template = choose_builtin_template(default="default", num_classes=2)
            return template, None
        if choice == "2":
            path = ask_file(
                _t('ask_custom_template_json'),
                required=True,
            )

            return path, None

        if choice in {"b", "back"}:
            return None, None

        print(_t('unknown_choice'))


def _ask_landmark_trajectory_options() -> Dict[str, Any]:
    """Collect optional trajectory settings for interactive state rendering."""
    enabled = parse_yes_no(
        ask(
            _t('ask_show_landmark_trajectory'),
            default="n",
            required=False,
        ).strip().lower(),
        default=False,
    )
    options: Dict[str, Any] = {
        "showLandmarkTrajectory": enabled,
        "landmarkTrajectoryInterval": 1,
        "landmarkTrajectoryWindow": 1,
        "landmarkTrajectoryAlpha": None,
        "landmarkTrajectoryLinewidth": None,
        "landmarkTrajectoryFadeOut": None,
        "landmarkTrajectoryFadeBasis": None,
        "landmarkTrajectoryFadeRule": None,
        "landmarkTrajectoryFadeTimeUnit": None,
        "landmarkTrajectoryFadeAlphaScale": None,
    }
    if not enabled:
        return options

    options["landmarkTrajectoryInterval"] = ask_int(
        _t('ask_landmark_trajectory_interval'),
        default=1,
    ) or 1
    options["landmarkTrajectoryWindow"] = ask_int(
        _t('ask_landmark_trajectory_window'),
        default=1,
    ) or 1

    basis = ask(
        _t('ask_landmark_trajectory_fade_basis'),
        default="1",
        required=False,
    ).strip().lower()
    basis = "time" if basis in input_aliases('input_umap_cli_2_t_time') else "epoch"
    options["landmarkTrajectoryFadeBasis"] = basis

    time_unit = "seconds"
    if basis == "time":
        raw_unit = ask(
            _t('ask_landmark_trajectory_fade_time_unit'),
            default="1",
            required=False,
        ).strip().lower()
        if raw_unit in input_aliases('input_umap_cli_2_m_min_minute_minutes'):
            time_unit = "minutes"
    options["landmarkTrajectoryFadeTimeUnit"] = time_unit

    unit = _t('word_epoch') if basis == "epoch" else (
        _t('word_minute') if time_unit == "minutes"
        else _t('word_second')
    )
    fade_text = ask(
        _t('ask_landmark_trajectory_fade_out').format(unit=unit),
        default="None",
        required=False,
    ).strip()
    if fade_text.lower() not in {"", "none", "null", "off", "false"}:
        try:
            fade_out = float(fade_text)
        except Exception:
            fade_out = None
        options["landmarkTrajectoryFadeOut"] = fade_out
        if fade_out == 0:
            options["showLandmarkTrajectory"] = False
        elif fade_out is not None and fade_out > 0:
            rule = ask(
                _t('ask_landmark_trajectory_fade_rule').format(threshold=fade_out, unit=unit),
                default="1",
                required=False,
            ).strip().lower()
            options["landmarkTrajectoryFadeRule"] = (
                "after" if rule in input_aliases('input_umap_cli_2_after') else "before"
            )
            options["landmarkTrajectoryFadeAlphaScale"] = ask_float(
                _t('ask_landmark_trajectory_fade_alpha_scale'),
                default=0.25,
            )
    return options


def restore_state_figure_interactive() -> None:
    print_box(_t('restore_state_figure'))

    mode = _visual_input(
        _t('restore_single_or_many'), "restore"
    )

    is_many = mode == "2"

    if is_many:
        model_dir = ask_dir(_t('ask_model_dir'), required=True)
        model = None
    else:
        model = ask_file(_t('ask_model_file'), required=True)
        model_dir = None

    para_dict = ask_file(_t('ask_para_dict'), required=True)
    train = ask_file(_t('ask_train_file'), required=True)
    val = ask_file(_t('ask_val_file'), required=True)

    template, vis_config = choose_visual_template_for_restore()

    if template is None and vis_config is None:
        return

    output_dir = ask(
        _t('ask_output_dir'),
        default="./umap_render" if is_many else "./umap_preview",
        kind=_t('matrix_parameter_path_type'),
    )

    batch_size = ask_int(_t('ask_batch_size'), default=32) or 32
    device = ask(_t('ask_device'), default="auto")
    dtype = ask(_t('ask_dtype'), default="float32")
    model_mode = ask(_t('ask_model_mode'), default="dense")


    # Reuse the training dataset's class count during restoration.
    apply_zscore_text = ask(
        _t('ask_apply_zscore'),
        default="n",
        required=False,
    ).strip().lower()

    apply_zscore = parse_yes_no(apply_zscore_text, default=False)

    fit_lm_text = ask(
        _t('ask_fit_landmarks_with_samples'),
        default="n",
        required=False,
    ).strip().lower()

    fit_landmarks_with_samples = parse_yes_no(fit_lm_text, default=False)
    trajectory_options = _ask_landmark_trajectory_options()

    if is_many:
        interval = ask_int(
            _t('ask_vis_interval'),
            default=1,
        ) or 1

        args = argparse.Namespace(
            modelDir=model_dir,
            paraDict=para_dict,
            train=train,
            val=val,
            template=template,
            outputDir=output_dir,
            visInterval=interval,
            modelMode=model_mode,
            batchSize=batch_size,
            device=device,
            dtype=dtype,
            applyLog1p=None,
            applyZscore=apply_zscore,
            fitLandmarksWithSamples=fit_landmarks_with_samples,
            randomState=42,
            numClasses=None,
            interactive=True,
            **trajectory_options,
        )

        render_many(args)

    else:
        name = ask(_t('ask_output_name'), default="current")

        args = argparse.Namespace(
            model=model,
            paraDict=para_dict,
            train=train,
            val=val,
            template=template,
            outputDir=output_dir,
            name=name,
            modelMode=model_mode,
            batchSize=batch_size,
            device=device,
            dtype=dtype,
            applyLog1p=None,
            applyZscore=apply_zscore,
            fitLandmarksWithSamples=fit_landmarks_with_samples,
            randomState=42,
            numClasses=None,
            interactive=True,
            **trajectory_options,
        )

        render_one(args)


# ==========================
# Video
# ==========================
def video_interactive() -> None:
    print_box(_t('generate_video'))

    input_dir = ask_dir(_t('ask_input_dir'), required=True)
    output_name = ask(_t('ask_output_video'), default="umap_training.mp4")
    fps = ask_int(_t('ask_fps'), default=5) or 5
    frame_prefix = ask(_t('ask_frame_prefix'), default="umap_epoch_")

    create_umap_video(
        input_dir,
        output_name=output_name,
        fps=int(fps),
        frame_prefix=frame_prefix,
        ffmpeg_path="ffmpeg",
    )


# ==========================
# CLI parser
# ==========================
def _add_trajectory_arguments(parser) -> None:
    """Attach the common landmark-trajectory CLI surface to a subcommand."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--showLandmarkTrajectory", dest="showLandmarkTrajectory",
        action="store_true", default=None,
        help=_t("show_landmark_trajectory_desc_arg"),
    )
    group.add_argument(
        "--hideLandmarkTrajectory", dest="showLandmarkTrajectory",
        action="store_false", help=_t("hide_landmark_trajectory_desc_arg"),
    )
    parser.add_argument("--landmarkTrajectoryInterval", type=int, default=None,
                        help=_t("landmark_trajectory_interval_desc_arg"))
    parser.add_argument("--landmarkTrajectoryWindow", type=int, default=None,
                        help=_t("landmark_trajectory_window_desc_arg"))
    parser.add_argument("--landmarkTrajectoryAlpha", type=float, default=None,
                        help=_t("landmark_trajectory_alpha_desc_arg"))
    parser.add_argument("--landmarkTrajectoryLinewidth", type=float, default=None,
                        help=_t("landmark_trajectory_linewidth_desc_arg"))
    parser.add_argument("--landmarkTrajectoryFadeOut", default=None,
                        help=_t("landmark_trajectory_fade_out_desc_arg"))
    parser.add_argument("--landmarkTrajectoryFadeBasis", choices=["epoch", "time", "frame"], default=None,
                        help=_t("landmark_trajectory_fade_basis_desc_arg"))
    parser.add_argument("--landmarkTrajectoryFadeRule",
                        choices=["older_than", "before", "after", "linear"], default=None,
                        help=_t("landmark_trajectory_fade_rule_desc_arg"))
    parser.add_argument("--landmarkTrajectoryFadeTimeUnit",
                        choices=["seconds", "minutes"], default=None,
                        help=_t("landmark_trajectory_fade_time_unit_desc_arg"))
    parser.add_argument("--landmarkTrajectoryFadeAlphaScale", type=float, default=None,
                        help=_t("landmark_trajectory_fade_alpha_scale_desc_arg"))
    global_fade = parser.add_mutually_exclusive_group()
    global_fade.add_argument(
        "--landmarkTrajectoryGlobalFade", dest="landmarkTrajectoryGlobalFade",
        action="store_true", default=None,
        help=_t("landmark_trajectory_global_fade_desc_arg"),
    )
    global_fade.add_argument(
        "--noLandmarkTrajectoryGlobalFade", dest="landmarkTrajectoryGlobalFade",
        action="store_false", help=_t("landmark_trajectory_no_global_fade_desc_arg"),
    )
    parser.add_argument("--landmarkTrajectoryGlobalFadeFrames", type=int, default=None,
                        help=_t("landmark_trajectory_global_fade_frames_desc_arg"))
    rolling_fade = parser.add_mutually_exclusive_group()
    rolling_fade.add_argument(
        "--landmarkTrajectoryRollingFade", dest="landmarkTrajectoryRollingFade",
        action="store_true", default=None,
        help=_t("landmark_trajectory_rolling_fade_desc_arg"),
    )
    rolling_fade.add_argument(
        "--noLandmarkTrajectoryRollingFade", dest="landmarkTrajectoryRollingFade",
        action="store_false", help=_t("landmark_trajectory_no_rolling_fade_desc_arg"),
    )
    parser.add_argument("--landmarkTrajectoryRollingFrames", type=int, default=None,
                        help=_t("landmark_trajectory_rolling_frames_desc_arg"))


def build_parser():
    from common.cli_help import ArgumentParser
    parser = ArgumentParser(
        description=_t('matrix_visual_script_desc'),
    )

    parser.add_argument("--lang", choices=["en", "cn"], default=get_language(), help=_t('lang_desc'))

    parser.add_argument('--help-topic', nargs='?', const='cli', choices=('cli',), help=_t('matrix_help_cli'))

    sub = parser.add_subparsers(dest="cmd", required=False)

    p_template = sub.add_parser("template", help=_t('matrix_visual_cli_template'))
    p_template.set_defaults(func=lambda args: template_management_menu())

    p_recover = sub.add_parser("recover", help=_t('matrix_visual_cli_recover'))
    p_recover.add_argument("--model", type=str, help=_t('matrix_visual_cli_model'))
    p_recover.add_argument("--paraDict", type=str, help=_t('matrix_visual_cli_para_dict'))
    p_recover.add_argument("--train", type=str, help=_t('matrix_visual_cli_train'))
    p_recover.add_argument("--val", type=str, help=_t('matrix_visual_cli_val'))
    p_recover.add_argument("--template", type=str, default="default", help=_t('matrix_visual_cli_template_name'))
    p_recover.add_argument("--visual-config", dest="visual_config", metavar="JSON", help=(_t('help_visualize_matrix__visual_config_meaning')))
    p_recover.add_argument("--outputDir", type=str, default=None, help=_t('matrix_visual_cli_output_dir'))
    p_recover.add_argument("--name", type=str, default="current", help=_t('matrix_visual_cli_name'))
    p_recover.add_argument("--modelMode", choices=["dense", "sparse"], default="dense", help=_t('matrix_visual_cli_model_mode'))
    p_recover.add_argument("--batchSize", type=int, default=32, help=_t('matrix_visual_cli_batch_size'))
    p_recover.add_argument("--device", type=str, default="auto", help=_t('matrix_visual_cli_device'))
    p_recover.add_argument("--dtype", type=str, default="float32", help=_t('matrix_visual_cli_dtype'))

    p_recover.add_argument(
        "--applyLog1p",
        dest="applyLog1p",
        action="store_true",
        default=None,
        help=_t('matrix_visual_cli_apply_log1p'),
    )

    p_recover.add_argument(
        "--noApplyLog1p",
        dest="applyLog1p",
        action="store_false",
        help=_t('matrix_visual_cli_no_log1p'),
    )

    p_recover.add_argument("--applyZscore", action="store_true", help=_t('matrix_visual_cli_apply_zscore'))

    p_recover.add_argument(
        "--fitLandmarksWithSamples",
        action="store_true",
        help=_t('matrix_visual_cli_fit_landmarks'),
    )

    p_recover.add_argument("--randomState", type=int, default=42, help=_t('matrix_visual_cli_random_state'))
    p_recover.add_argument("--numClasses", type=int, default=None, help=_t('matrix_visual_cli_num_classes'))
    _add_trajectory_arguments(p_recover)
    p_recover.set_defaults(func=render_one)

    p_recover_dir = sub.add_parser("recover-dir", help=_t('matrix_visual_cli_recover_dir'))
    p_recover_dir.add_argument("--modelDir", type=str, help=_t('matrix_visual_cli_model_dir'))
    p_recover_dir.add_argument("--paraDict", type=str, help=_t('matrix_visual_cli_para_dict'))
    p_recover_dir.add_argument("--train", type=str, help=_t('matrix_visual_cli_train'))
    p_recover_dir.add_argument("--val", type=str, help=_t('matrix_visual_cli_val'))
    p_recover_dir.add_argument("--template", type=str, default="default", help=_t('matrix_visual_cli_template_name'))
    p_recover_dir.add_argument("--visual-config", dest="visual_config", metavar="JSON", help=(_t('help_visualize_matrix__visual_config_meaning')))
    p_recover_dir.add_argument("--outputDir", type=str, default=None, help=_t('matrix_visual_cli_output_dir'))
    p_recover_dir.add_argument("--visInterval", type=int, default=None, help=_t('matrix_visual_cli_vis_interval'))
    p_recover_dir.add_argument("--modelMode", choices=["dense", "sparse"], default="dense", help=_t('matrix_visual_cli_model_mode'))
    p_recover_dir.add_argument("--batchSize", type=int, default=32, help=_t('matrix_visual_cli_batch_size'))
    p_recover_dir.add_argument("--device", type=str, default="auto", help=_t('matrix_visual_cli_device'))
    p_recover_dir.add_argument("--dtype", type=str, default="float32", help=_t('matrix_visual_cli_dtype'))

    p_recover_dir.add_argument(
        "--applyLog1p",
        dest="applyLog1p",
        action="store_true",
        default=None,
        help=_t('matrix_visual_cli_apply_log1p'),
    )

    p_recover_dir.add_argument(
        "--noApplyLog1p",
        dest="applyLog1p",
        action="store_false",
        help=_t('matrix_visual_cli_no_log1p'),
    )

    p_recover_dir.add_argument("--applyZscore", action="store_true", help=_t('matrix_visual_cli_apply_zscore'))

    p_recover_dir.add_argument(
        "--fitLandmarksWithSamples",
        action="store_true",
        help=_t('matrix_visual_cli_fit_landmarks'),
    )

    p_recover_dir.add_argument("--randomState", type=int, default=42, help=_t('matrix_visual_cli_random_state'))
    p_recover_dir.add_argument("--numClasses", type=int, default=None, help=_t('matrix_visual_cli_num_classes'))
    _add_trajectory_arguments(p_recover_dir)
    p_recover_dir.set_defaults(func=render_many)

    p_video = sub.add_parser("video", help=_t('matrix_visual_cli_video'))
    p_video.add_argument("--inputDir", type=str, help=_t('matrix_visual_cli_input_dir'))
    p_video.add_argument("-o", "--output", type=str, default="umap_training.mp4", help=_t('matrix_visual_cli_output'))
    p_video.add_argument("--fps", type=int, default=5, help=_t('matrix_visual_cli_fps'))
    p_video.add_argument("--framePrefix", type=str, default="umap_epoch_", help=_t('matrix_visual_cli_frame_prefix'))

    def _cmd_video(args):
        ffmpeg = 'ffmpeg'
        from common.configuration import resolve_visual_options

        selected = resolve_visual_options(args)
        if selected:
            values = selected[1]['parameters']
            explicit_fps = any(token.split('=', 1)[0] == '--fps' for token in getattr(args, '_argv', []))
            if not explicit_fps:
                args.fps = values.get('fps', args.fps)
            ffmpeg = values.get('ffmpeg_path', ffmpeg)
        return create_umap_video(
            args.inputDir,
            output_name=args.output,
            fps=int(args.fps),
            frame_prefix=args.framePrefix,
            ffmpeg_path=ffmpeg,
        )

    p_video.add_argument("--visual-config", dest="visual_config", metavar="JSON", help=(_t('help_visualize_matrix__visual_config_meaning_2')))
    p_video.set_defaults(func=_cmd_video)

    return parser


# ==========================
# Main menu
# ==========================
def main_menu() -> int:
    while True:
        print_heading(_t('title'))
        print_menu([
            _t('main_menu_template'), _t('main_menu_restore'), _t('main_menu_video'),
            _t('matrix_visual_menu_help'), _t('menu_lang'), _t('menu_quit'),
        ])
        print()

        try:
            choice = _visual_input(_t('choice_prompt'), "menu").lower()
        except KeyboardInterrupt:
            print()
            continue

        if choice == "1":
            try:
                template_management_menu()
            except (KeyboardInterrupt, _VisualBack):
                print()
            continue

        if choice == "2":
            try:
                restore_state_figure_interactive()
            except (KeyboardInterrupt, _VisualBack):
                print()
            continue

        if choice == "3":
            try:
                video_interactive()
            except (KeyboardInterrupt, _VisualBack):
                print()
            continue

        if choice == '4':
            try:
                _show_visual_usage_help()
            except (KeyboardInterrupt, _VisualBack):
                print()
            continue

        if choice == "l":
            set_language("cn" if get_language() == "en" else "en")
            print(_t('lang_switched').format(get_language().upper()))
            continue

        if choice == "q":
            print(_t('exit'))
            return 0

        print(_t('unknown_choice'))


# ==========================
# Entry
# ==========================
def prepare_visual_arguments(args, parser):
    """Read drawing settings before collecting required rendering inputs."""
    if args.cmd not in ('recover', 'recover-dir', 'video'):
        return
    from common.configuration import resolve_visual_options

    selected = resolve_visual_options(args)
    if args.cmd != 'video' and selected and not selected[1]['parameters'].get('enable_visualization', True):
        print(_t('matrix_visual_disabled'))
        return False
    if args.cmd in {'recover', 'recover-dir'} and args.paraDict:
        from common.configuration import read_task_config
        try:
            recorded = read_task_config(args.paraDict)
        except ValueError:
            recorded = {}
        args.train = args.train or recorded.get('trainFile')
        args.val = args.val or recorded.get('valFile')
    fields = [('inputDir', 'ask_input_dir', True)] if args.cmd == 'video' else [
        ('modelDir', 'ask_model_dir', True) if args.cmd == 'recover-dir' else ('model', 'ask_model_file', False),
        ('paraDict', 'ask_para_dict', False), ('train', 'ask_train_file', False), ('val', 'ask_val_file', False),
    ]
    for field, prompt, directory in fields:
        if getattr(args, field, None):
            continue
        if selected is None and not sys.stdin.isatty():
            parser.error('--' + field + ' ' + _t('required'))
        reader = ask_dir if directory else ask_file
        setattr(args, field, reader(_t(prompt), required=True))


from common.cli_help import in_project_directory, relative_path, normalize_paths, display_path


@in_project_directory
def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    from common.cli_help import try_cli_help
    status = try_cli_help(list(argv), 'src/visualize.py')
    if status is not None:
        return status

    load_trans(TRANSLATIONS_FILE)

    from common.cli_help import ArgumentParser
    pre_parser = ArgumentParser(add_help=False)
    pre_parser.add_argument("--lang", choices=["en", "cn"], default=get_language())
    pre_args, remaining = pre_parser.parse_known_args(argv)

    set_language(pre_args.lang)

    known_cmds = {"template", "recover", "recover-dir", "video"}

    has_cmd = any(x in known_cmds for x in remaining)

    if len(argv) == 0:
        return main_menu()

    if not has_cmd and not any(value in {'-h', '--help'} for value in argv):
        return main_menu()

    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "lang", None):
        set_language(args.lang)

    if args.cmd is None:
        parser.print_help()
        return 0

    args._argv = list(argv)
    try:
        if prepare_visual_arguments(args, parser) is False:
            return 0
        normalize_paths(vars(args))
        result = args.func(args)
    except (EOFError, KeyboardInterrupt):
        print()
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(_t('error') + f": {format_exception(exc) if get_language() == 'cn' else exc}\n", file=sys.stderr)
        return 1

    if isinstance(result, int):
        return result

    return 0
