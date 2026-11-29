#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Shared configuration, parameter artifacts and workflow dispatch.

Responsibilities
----------------
- Load, expand and export Landmark settings and model metadata.
- Coordinate local-data workflows, guided choices and model execution.
"""

from __future__ import annotations


import argparse
import contextlib
import copy
import json
import os
import shlex
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping, Sequence

from common.cli_help import (
    ArgumentParser, display_paths, normalize_paths,
    set_language, language as get_language, t as _t, table,
    parameter_metadata, option_name, column_widths, wrap, terminal_width,
    print_menu, print_heading, print_help_panel, relative_path,
    format_exception, language_from_args, terminal_warnings, resolve_input_path,
    parameter_group_key, ordered_groups,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PARAMETER_FILE = 'paraDict.pt'
BEST_WEIGHT_FILE = 'bestStatDict.pt'




def load_model_parameters(path):
    """Read a model parameter artifact or a historical initialization dictionary."""
    path = Path(path).expanduser()
    if path.suffix.lower() == '.json':
        return read_json(path)
    import torch
    try:
        value = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        value = torch.load(path, map_location='cpu')
    except RuntimeError as exc:
        if 'Invalid magic number' not in str(exc):
            raise
        import pickle
        with path.open('rb') as stream:
            value = pickle.load(stream)
    if not isinstance(value, dict):
        raise ValueError(_t('error_model_parameters_mapping'))
    version = value.get('model_parameters_version')
    if version is not None and version != 1:
        raise ValueError(_t('error_model_parameters_version', version=version))
    return value


def model_parameter_values(path):
    """Return the constructor metadata used by an existing model implementation."""
    value = load_model_parameters(path)
    parameters = value.get('model_parameters', value)
    if not isinstance(parameters, dict):
        raise ValueError(_t('error_model_parameters_mapping'))
    return copy.deepcopy(parameters)


def read_task_config(path):
    """Read JSON input settings or the task settings embedded in a parameter PT."""
    path = Path(path).expanduser()
    if path.suffix.lower() == '.json':
        return read_json(path)
    value = load_model_parameters(path)
    config = value.get('task_config')
    if not isinstance(config, dict):
        raise ValueError(_t('error_model_parameters_task_missing'))
    return copy.deepcopy(config)


# ==========================
# Public and resolved training settings
# ==========================

def public_training_config(config):
    """Export only settings used by the selected experiment."""
    x = copy.deepcopy(config)
    for key in ('draft_state', 'provenance', 'config_schema_version', 'config_state'):
        x.pop(key, None)
    if isinstance(x.get('model'), dict):
        for key in ('date', 'task_id'):
            x.get('task', {}).pop(key, None)
        for key in ('project_root', 'model_file', 'source_config'):
            x.get('paths', {}).pop(key, None)
        for key in ('inspection', 'preprocessing_state', 'input_spec', 'label_mapping', 'format_source'):
            x.get('data', {}).pop(key, None)
        model = x['model']; kind = model.get('type'); model.pop('route_id', None)
        active = kind if kind in ('cnn', 'attention') else 'direct_landmark'
        for key in ('cnn', 'attention', 'direct_landmark'):
            if key != active: model.pop(key, None)
        section = model.get(active, {})
        if x.get('data', {}).get('input_format') != 'BF':
            for key in ('lift_type', 'lift_dim', 'custom_lift'): section.pop(key, None)
        if active == 'attention':
            if section.get('frontend') != 'external_scalar': section.pop('external_scalar', None)
            if x.get('data', {}).get('input_format') != 'BCHW':
                for key in ('patch_size','patch_stride','patch_padding','patch_dilation'):section.pop(key,None)
        loss=x.get('loss',{});typ=loss.get('type')
        if typ != 'asl':loss.pop('asl',None)
        if typ != 'custom':loss.pop('custom',None)
        if typ not in ('ce','cross_entropy','weighted_ce'):loss.pop('class_weight',None)
        if typ not in ('bce','weighted_bce','bce_logits','bce_with_logits','asl'):loss.pop('pos_weight',None)
        for key in ('class_weight','pos_weight'):
            for k in ('resolved_values','train_source'):loss.get(key,{}).pop(k,None)
        if not loss.get('landmark_diversity',{}).get('enabled'):loss.pop('landmark_diversity',None)
        opt=x.get('optimizer',{});typ=opt.get('type','').lower()
        if typ != 'sgd':opt.pop('momentum',None)
        if typ not in ('adam','adamw','sparseadam'):
            for k in ('betas','eps','amsgrad'):opt.pop(k,None)
        if typ != 'custom':opt.pop('custom',None)
        sch=x.get('scheduler',{});typ=sch.get('type','none').lower()
        allowed={'step':{'step_size','gamma'},'steplr':{'step_size','gamma'},
                 'multistep':{'milestones','gamma'},'multisteplr':{'milestones','gamma'},
                 'cosine':{'t_max','eta_min'},'cosineannealinglr':{'t_max','eta_min'},
                 'plateau':{'factor','patience','monitor'},'reducelronplateau':{'factor','patience','monitor'},
                 'custom':{'custom'}}.get(typ,set())
        if typ in ('none','step','steplr','multistep','multisteplr','cosine','cosineannealinglr','plateau','reducelronplateau','custom'):
            x['scheduler']={k:v for k,v in sch.items() if k=='type' or k in allowed}
        if not x.get('visualization',{}).get('enabled'):x['visualization']={'enabled':False}
        # Remove empty extension hooks, not numerical/boolean experiment settings.
        def clean(v):
            if isinstance(v,dict):return {k:clean(a) for k,a in v.items() if not(k.startswith('custom_') and a is None)}
            return v
        x=clean(x)
    elif 'numLM' in x:
        if x.get('modelMode','dense') == 'dense':
            for key in ('lmChunkSize','checkpointChunks','offloadDevice','expandOn','pinOffload','sparseOpt','sparseLR','sparsePosLR','sparseWLR','sparseVoteLR'):x.pop(key,None)
        if not x.get('enableVisualization',False):
            for key in list(x):
                if key.startswith(('vis','landmarkTrajectory')) or key in ('samplePointSize','landmarkPointSize','wrongPointSize','showLandmarkTrajectory','sampleAlpha','landmarkAlpha','wrongAlpha','sampleColorPalette','landmarkColorPalette','classColors','landmarkColors','classNameMap','makeVideo','useLinuxTmpFrames','tmpFlushEveryNFrames'):x.pop(key,None)
        if x.get('kernel') != 'custom':
            for key in ('customKernelFile','customKernelFunc'):x.pop(key,None)
    return x

def expand_training_config(config, root=None):
    """Restore inactive defaults internally; built-ins are selected by model name."""
    if not isinstance(config.get('model'), dict): return copy.deepcopy(config)
    from common.training.settings import default_config
    result = default_config(root or PROJECT_ROOT)
    def merge_into(dst, src):
        for key,value in src.items():
            if isinstance(value,dict) and isinstance(dst.get(key),dict): merge_into(dst[key],value)
            else: dst[key]=copy.deepcopy(value)
    merge_into(result, config)
    result['paths']['project_root'] = str(root or PROJECT_ROOT)
    result['paths']['model_file'] = str(Path(root or PROJECT_ROOT)/'src/common/models/sequence.py')
    return result

def save_model_parameters(path, config, parameters=None, *, engine=None,
                          evaluation_metadata=None):
    """Atomically retain model metadata and the complete relative-path task settings."""
    import torch
    path = Path(path).expanduser()
    saved = normalize_paths(copy.deepcopy(config))
    previous = load_model_parameters(path) if path.is_file() else {}
    payload = {
        'model_parameters_version': 1,
        'engine': engine or engine_for(saved),
        'model_parameters': normalize_paths(copy.deepcopy(
            parameters if parameters is not None else previous.get('model_parameters', {})
        )),
        'task_config': saved,
        'evaluation_metadata': copy.deepcopy(
            evaluation_metadata if evaluation_metadata is not None
            else previous.get('evaluation_metadata', {})
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    os.close(handle)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    # The readable effective configuration travels with each new run.
    snapshot = public_training_config(saved)
    snapshot.pop('draft_state', None)
    run_root = path.parent.parent if path.parent.name == 'model' else path.parent
    write_json(run_root / 'training.json', snapshot)
    return path


def read_json(path):
    path = Path(path).expanduser()
    if path.suffix.lower() != '.json':
        raise ValueError(_t('error_configuration_configuration_files_must_use_json'))
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError(_t('error_configuration_the_json_configuration_must_be_an_object'))
    return value


def prepared_data_ready(output_root, directories):
    """Check whether local preparation outputs are complete."""
    root = Path(output_root)
    ready = all((root / name / 'preprocessing.json').is_file() and
                all((root / name / (split + '.pt')).is_file() and
                    (root / name / (split + '.pt')).stat().st_size > 0
                    for split in ('train', 'val', 'test')) for name in directories)
    if ready:
        try:
            ready = all(isinstance(json.loads((root / name / 'preprocessing.json').read_text(encoding='utf-8')), dict)
                        for name in directories)
        except (OSError, ValueError):
            ready = False
    if ready:
        print(_t('workflow_prepared_ready', path=relative_path(root)))
    return ready


def write_json(path, value):
    path = Path(path).expanduser()
    if path.suffix.lower() != '.json':
        raise ValueError(_t('error_configuration_configuration_files_must_use_json'))
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as stream:
            json.dump(display_paths(value), stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def merge(left, right):
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(left.get(key), dict):
            merge(left[key], value)
        else:
            left[key] = copy.deepcopy(value)
    return left


def assignments(values):
    result = []
    for item in values:
        key, separator, raw = item.partition('=')
        if not separator or not key.strip():
            raise ValueError(_t('error_configuration_expected_key_value') + item)
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        result.append((key.strip(), value))
    return result


def engine_for(config, requested=None):
    detected = 'sequence' if isinstance(config.get('model'), dict) else 'matrix'
    if requested and requested != detected:
        raise ValueError(_t('error_configuration_configuration_and_engine_differ'))
    return requested or detected


def command(stage, arguments):
    values = ['python', 'src/' + stage + '.py', *[str(value) for value in arguments]]
    if os.name == 'nt':
        import subprocess
        return subprocess.list2cmdline(values)
    return shlex.join(values)


@contextlib.contextmanager
def command_arguments(arguments, stage):
    previous = sys.argv
    sys.argv = [str(PROJECT_ROOT / 'src' / (stage + '.py')), *arguments]
    try:
        yield
    finally:
        sys.argv = previous


def configuration_help(stage, language=None):
    print('\n' + _t('workflow_' + stage))
    print(_t('workflow_context_help'))


def parameter_help_requested(args, parser):
    if args.help_params:
        print(parser.format_parameters(args.help_params), end='')
        return True
    return False


def _guided_choice(
    prompt: str,
    choices: Sequence[tuple[str, str]],
    default: str | None = None,
    *,
    allow_back: bool = True,
    help_title: str | None = None,
    help_text: str | Callable[[], str] | None = None,
    title: str | None = None,
    show_title: bool = True,
    section_titles: Mapping[int, str] | None = None,
) -> str:
    display_rows: list[tuple[str, str, str]] = []
    for index, (value, label) in enumerate(choices, 1):
        display_key = value if not allow_back and value in {"l", "q"} else str(index)
        display_rows.append((display_key, value, label))
    display_map = {key: value for key, value, _label in display_rows}

    if show_title:
        print(f"\n--- {title or prompt} ---")
    if title:
        if prompt.startswith(_t("config_choice_select")):
            question = prompt
        elif prompt.startswith(_t("config_read_text_select")):
            question = _t("config_read_text_select_2", p0=prompt[len(_t("config_read_text_select")):])
        elif prompt.startswith(_t("config_choice_would_you_like")) or prompt.endswith(("？", "?")):
            question = prompt
        else:
            question = _t("config_read_text_select_2", p0=f'{prompt}')
        print(_t("ui_prompt_colon", question=question.rstrip('：:')))
    menu_rows = []
    for index, (display_key, value, label) in enumerate(display_rows, 1):
        if section_titles and index in section_titles:
            menu_rows.append("\n" + _t("ui_prompt_colon", question=section_titles[index]))
        suffix = _t("config_choice_default") if value == default else ""
        menu_rows.append((display_key, f"{label} {suffix}".rstrip()))
    if allow_back:
        menu_rows.append(_t("config_choice_b_back_parameter_help"))
    print_menu(menu_rows)
    print()
    while True:
        raw = input(_t("config_choice_select_2") if show_title else _t("config_choice_choose")).strip()
        if allow_back and raw.lower() in {"b", "back", _t("config_read_text_message"), _t("config_read_text_message_2")}:
            raise InterruptedError
        if raw == "?":
            option_lines = [_t("config_choice_available_options")]
            for index, (display_key, value, label) in enumerate(display_rows, 1):
                if section_titles and index in section_titles:
                    option_lines.append("\n" + _t("ui_prompt_colon", question=section_titles[index]))
                default_note = _t("config_choice_default") if value == default else ""
                option_lines.append(
                    _t("config_choice_configuration_value", p0=f'{display_key}', p1=f'{label}', p2=f'{value}', p3=f'{default_note}').rstrip()
                )
            fallback = _t("config_choice_current_selection", p0=f'{prompt}')
            body = (help_text() if callable(help_text) else help_text) or fallback
            print_help_panel(
                help_title or _t("config_yes_no_current_selection_description"),
                body + "\n\n" + "\n".join(option_lines),
            )
            continue
        if not raw and default is not None:
            return default
        if raw in display_map:
            return display_map[raw]
        if raw in {value for value, _ in choices}:
            return raw
        print(_t("config_choice_invalid_selection"))


def _guided_yes_no(
    prompt: str,
    default: bool = False,
    *,
    allow_back: bool = True,
    help_title: str | None = None,
    help_text: str | Callable[[], str] | None = None,
    title: str | None = None,
) -> bool:
    print(f"\n--- {title or prompt.rstrip('？?')} ---")
    print(_t("config_yes_no_y_n_default", p0=f"{prompt.rstrip('：:')}", p1=_t("ui_yes") if default else _t("ui_no")))
    if allow_back:
        print_menu(_t("config_read_text_b_back_parameter_help") + "\n")
    while True:
        value = input(">> ").strip().lower()
        if allow_back and value in {"b", "back", _t("config_read_text_message"), _t("config_read_text_message_2")}:
            raise InterruptedError
        if value == "?":
            fallback = (
                _t("config_yes_no_current_question_enter_y_yes_n_no", p0=f'{prompt}')
            )
            print_help_panel(
                help_title or _t("config_yes_no_current_selection_description"),
                (help_text() if callable(help_text) else help_text) or fallback,
            )
            continue
        if not value:
            return default
        if value in {"y", "yes", "1", "true", _t("config_yes_no_message")}:
            return True
        if value in {"n", "no", "0", "false", _t("config_yes_no_message_2")}:
            return False
        print(_t("config_yes_no_enter_y_n"))

def show_workflow_help(stage, parser):
    """Keep reference question sections and parameter panels for each workflow."""
    common = [('features', _t('guided_question_features'))]
    if stage == 'train':
        common.extend([
            ('first', _t('config_show_help_how_do_i_complete_new_training_run')),
            ('config', _t('guided_question_config')),
            ('inspect', _t('config_help_inspect_dataset_question')),
            ('predict', _t('config_help_evaluate_model_question')),
        ])
    else:
        common.extend([('first', _t('guided_question_first_' + stage)),
                       ('config', _t('guided_question_config'))])
        if stage == 'data':
            common.append(('inspect', _t('config_help_inspect_dataset_question')))
        if stage == 'visualize':
            common.extend([('selection', _t('guided_question_visual_data')),
                           ('template', _t('guided_question_visual_template'))])
    common.extend([('commands', _t('config_show_help_interactive_command_parameter_input_method')),
                   ('cli', _t('config_show_help_how_do_i_run_command_line'))])
    parameters = ([('model', _t('guided_parameters_model')),
                   ('training', _t('guided_parameters_training'))] if stage == 'train' else
                  [('parameters', _t('guided_parameters_' + {'predict': 'prediction', 'visualize': 'visualization'}.get(stage, stage)))])
    choices = [*common, *parameters,
               ('query', _t('config_show_help_query_parameter_search_parameters'))]
    while True:
        try:
            selected = _guided_choice(_t('main_interactive_main_help'), choices,
                section_titles={1: _t('config_show_help_common_problems'),
                                len(common) + 1: _t('config_show_help_parameter_help')},
                help_text=_t('guided_help_parameter_navigation'))
            if selected == 'cli':
                show_commands(stage, get_language(), interactive=True)
            elif selected in {'model', 'training', 'parameters'}:
                _guided_parameter_catalog(stage, parser, selected)
            elif selected == 'query':
                _guided_parameter_query(stage, parser)
            else:
                key = {
                    'features': 'guided_help_features_' + stage,
                    'first': 'guided_help_first_' + stage,
                    'config': 'guided_help_config', 'inspect': 'guided_help_inspect',
                    'predict': 'guided_help_first_predict', 'commands': 'guided_help_commands',
                    'selection': 'guided_help_visual_data', 'template': 'guided_help_visual_template',
                }[selected]
                print_help_panel(_t('main_interactive_main_help'), _t(key))
        except InterruptedError:
            return



def _guided_parameter_fields(stage, parser):
    """Read native field descriptions without importing model or plotting libraries."""
    fields, seen = [], set()
    for action in parser._actions:
        if not action.option_strings or action.help == argparse.SUPPRESS:
            continue
        name = option_name(', '.join(action.option_strings))
        group = parameter_group_key(action.dest, stage)
        if group in {'help_group_interface', 'help_group_configuration'}:
            continue
        seen.add(name)
        kind = 'bool' if action.nargs == 0 else getattr(action.type, '__name__', 'str')
        if any(token in action.dest for token in ('file', 'dir', 'path', 'template')):
            kind = 'path'
        fields.append(dict(name=name, type=kind, default=action.default,
                           meaning=action.help or '', group_key=group, choices=action.choices))
    for engine, rows in parameter_metadata(stage).items():
        if parser.reference_engine and engine in {'matrix', 'sequence'} and engine != parser.reference_engine:
            continue
        for row in rows:
            name = option_name(row['name'])
            if name in seen or name == '--yes':
                continue
            fields.append(dict(row, name=name, meaning=_t(row['meaning_key']), engine=engine))
    return fields


def _guided_parameter_kind(row):
    kind = row.get('type', 'str')
    if kind in {'bool', 'flag'}:
        return _t('config_parameter_kind_boolean')
    if kind == 'path' or any(token in row['name'].lower() for token in ('file', 'path', 'dir')):
        return _t('config_parameter_kind_path')
    if row.get('choices'):
        return _t('config_parameter_kind_choice')
    keys = {'str': 'text', 'int': 'integer', 'float': 'decimal',
            'list': 'list', 'JSON': 'json'}
    return _t('config_parameter_kind_' + keys.get(kind, 'json'))


def _guided_parameter_rows(rows):
    from common.cli_help import indent_help_text
    lines = []
    for row in rows:
        name = row['name'].removeprefix('--')
        lines.append('- ' + name + ' = ' + json.dumps(row.get('default'), ensure_ascii=False, default=str))
        lines.append(indent_help_text(_t('config_print_settable_keys_type', p0=_guided_parameter_kind(row), p1=row['meaning']).lstrip()))
        lines.append(indent_help_text(_t('config_print_settable_keys_cli', p0=name).lstrip()))
    return '\n'.join(lines)


def _guided_parameter_catalog(stage, parser, section):
    rows = _guided_parameter_fields(stage, parser)
    if section == 'model':
        rows = [row for row in rows if row['group_key'].startswith('help_group_model')]
        print_help_panel(_t('guided_parameters_model'), _guided_parameter_rows(rows))
        return
    if section == 'training':
        rows = [row for row in rows if not row['group_key'].startswith('help_group_model')]
    groups = ordered_groups({row['group_key'] for row in rows})
    try:
        group = _guided_choice(_t('config_show_help_browse_parameters_by_category'),
            [(key, _t(key)) for key in groups], help_text=_t('guided_group_help'))
    except InterruptedError:
        return
    print_help_panel(_t(group), _guided_parameter_rows([row for row in rows if row['group_key'] == group]))


def _guided_parameter_query(stage, parser):
    from common.cli_help import indent_help_text
    print('\n--- ' + _t('guided_parameter_query_prompt') + ' ---')
    print_menu(_t('config_read_text_b_back_parameter_help') + '\n')
    fields = _guided_parameter_fields(stage, parser)
    while True:
        query = input('>> ').strip().removeprefix('--').lower()
        if query == 'b':
            return
        if query == '?':
            print_help_panel(_t('main_interactive_main_help'), _t('guided_help_parameter_navigation'))
            continue
        if not query:
            continue
        exact = [row for row in fields if row['name'].removeprefix('--').lower() == query]
        matches = exact or [row for row in fields if query in row['name'].lower() or query in row['meaning'].lower()]
        if not matches:
            print(_t('help_no_matching_parameters', value=query))
            continue
        if exact or len(matches) == 1:
            for row in matches:
                name = row['name'].removeprefix('--')
                lines = [_t('config_describe_parameter', p0=name),
                         _t('config_describe_type', p0=_guided_parameter_kind(row)),
                         _t('config_describe_description', p0=row['meaning']),
                         _t('config_describe_current_value', p0=json.dumps(row.get('default'), ensure_ascii=False, default=str))]
                if row.get('choices'):
                    lines.append(_t('config_describe_optional') + ' / '.join(map(str, row['choices'])))
                lines.append(_t('config_describe_command_line', p0=name))
                if _guided_parameter_kind(row) == _t('config_parameter_kind_path'):
                    lines.extend(('', _t('config_directory_location_help_current_location', p0=str(Path.cwd().resolve()))))
                print_help_panel(_t('main_interactive_main_help'), '\n'.join(lines))
            return
        print(_t('guided_parameter_query_matches', count=len(matches)))
        for row in matches:
            print('- ' + row['name'].removeprefix('--'))
            print(indent_help_text(row['meaning']))


def guided_workflow(stage, parser, operations):
    """Render one workflow menu and retain navigation after each operation."""
    help_factory = getattr(parser, 'help_factory', None)
    while True:
        print_heading(_t('workflow_title_' + stage))
        help_number = str(len(operations) + 1)
        print_menu([(str(i), _t(label)) for i, (label, _) in enumerate(operations, 1)]
                   + [(help_number, _t('main_interactive_main_help')),
                      ('l', _t('menu_switch_language')), ('q', _t('main_interactive_main_exit'))])
        choice = input(_t('config_choice_select_2')).strip().lower()
        if choice == 'q':
            return 0
        if choice == 'l':
            set_language('cn' if get_language() == 'en' else 'en')
            if help_factory:
                parser = help_factory()
            continue
        if choice in {help_number, '?'}:
            show_workflow_help(stage, parser)
            continue
        if choice.isdigit() and 1 <= int(choice) <= len(operations):
            try:
                operations[int(choice) - 1][1]()
            except (InterruptedError, KeyboardInterrupt):
                pass
            except Exception as exc:
                if type(exc).__name__ not in {'BackRequested', '_MatrixBack', '_DataBack'}:
                    print(_t('workflow_operation_failed', error=format_exception(exc)), file=sys.stderr)
        else:
            print(_t('invalid_choice'))


def guided_training(engine=None):
    """Select a model and allow the first task input to return to that choice."""
    while True:
        if engine == 'matrix':
            model_type = 'matrix'
        else:
            choices = [(name, _t('workflow_model_' + name))
                       for name in ('matrix', 'landmark3d', 'landmark4d', 'cnn', 'attention')]
            model_type = _guided_choice(
                _t('workflow_model_type'), choices[1:] if engine == 'sequence' else choices,
                help_text=_t('workflow_model_type_help'))
        if model_type == 'matrix':
            from common.training import matrix_training as trainer
            trainer.load_trans()
            try:
                trainer._matrix_new_training_flow()
            except trainer._MatrixBack:
                if engine == 'matrix':
                    raise
                continue
            return
        print(_t('msg_loading_required_libs'), flush=True)
        from common.training.settings import ConfigManager, new_config_wizard, BackRequested
        from common.training.sequence_training import run_training_config
        from common.data_evaluation import set_language as set_runtime_language
        set_runtime_language(get_language())
        manager = ConfigManager(PROJECT_ROOT)
        try:
            loaded, path = new_config_wizard(manager, model_type=model_type)
        except BackRequested:
            continue
        run_training_config(manager, loaded, path, show_command=True)
        return


def inferred_training_engine(overrides, remaining):
    keys = [key for key, _ in assignments(overrides)]
    flags = [value[2:].split('=', 1)[0] for value in remaining if value.startswith('--')]
    return 'sequence' if any('.' in key for key in [*keys, *flags]) else 'matrix'


COMMANDS = {'data': [('help', 'python src/data.py --help', 'command_data_1'), ('help', 'python src/data.py --help-topic', 'command_data_2'), ('help', 'python src/data.py --help-params', 'help_params_option'), ('data', 'python src/data.py --set inputFile=dataFiles/input.csv labelName=target outputFileNum=3 valScale=0.15,0.15 outputFileName=train,val,test outputDir=dataFiles/processed --yes', 'command_data_3'), ('data', 'python src/data.py --option 2 --inputFile dataFiles/input.pt --outputFileNum 3 --valScale 0.15,0.15 --outputDir dataFiles/processed --outputFileName train,val,test', 'command_data_4'), ('data', 'python src/data.py --inspect-data dataFiles/input.pt --inspect-format auto', 'command_data_5'), ('data', 'python src/data.py --set inputFile=dataFiles/input.csv labelName=target outputFileNum=3 valScale=0.15,0.15 outputFileName=train,val,test outputDir=dataFiles/processed', 'command_data_set'), ('data', 'python src/data.py --input-format BLD --inputFile dataFiles/custom_sequence/source.npz --output-dir dataFiles/custom_sequence/processed --yes', 'guided_command_sequence'), ('data', 'python src/data.py --input-format BCHW --source-type images --inputFile dataFiles/custom_image/source --image-mode RGB --image-size 28 28 --output-dir dataFiles/custom_image/processed --yes', 'guided_command_images'), ('data', 'python src/data.py --input-format BLD --source-type sequences --inputFile dataFiles/custom_sequence/records --label-file dataFiles/custom_sequence/labels.csv --output-dir dataFiles/custom_sequence/processed --yes', 'guided_command_records'), ('data', 'python src/data.py --input-format BLD --inputFile dataFiles/custom_sequence/source.zip --archive-member source.npz --output-dir dataFiles/custom_sequence/processed --yes', 'guided_command_zip'), ('guided', 'python src/data.py --lang cn', 'command_data_9')], 'train': [('help', 'python src/train.py --help', 'command_train_1'), ('help', 'python src/train.py --help-topic', 'command_train_2'), ('help', 'python src/train.py --help-params', 'help_params_option'), ('train', 'python src/train.py --config configs/training.json --yes', 'command_train_5'), ('train', 'python src/train.py --config configs/training.json --set training.epochs=100 paths.output_dir=runs/my_task/model --yes', 'command_train_6'), ('train', 'python src/train.py --config configs/training.json --set-file changes.txt --yes', 'command_train_7'), ('train', 'python src/train.py --engine matrix --trainFile dataFiles/train.pt --valFile dataFiles/val.pt --numLM 32 --epoches 100 --yes', 'command_train_8'), ('train', 'python src/train.py --engine sequence --new --task.name my_task --task.type single_label --model.type landmark3d --data.input_format BLD --data.train_path dataFiles/train.pt --data.validation_path dataFiles/val.pt --training.epochs 100 --yes', 'command_train_9'), ('guided', 'python src/train.py --lang cn', 'command_train_10')], 'predict': [('help', 'python src/predict.py --help', 'command_predict_1'), ('help', 'python src/predict.py --help-topic', 'command_predict_2'), ('help', 'python src/predict.py --help-params', 'help_params_option'), ('predict', 'python src/predict.py --task-dir runs/my_task/model --test-file dataFiles/test.pt --yes', 'command_predict_3'), ('predict', 'python src/predict.py --task-dir runs/my_task/model --test-file dataFiles/test.pt --evaluation-output runs/my_task/evaluation_export --yes', 'command_predict_4'), ('predict', 'python src/predict.py --set task_dir=runs/my_task/model test_file=dataFiles/test.pt evaluation_output=runs/my_task/evaluation_export --yes', 'command_predict_set'), ('guided', 'python src/predict.py --lang cn', 'command_predict_5')], 'visualize': [('help', 'python src/visualize.py --help', 'command_visualize_1'), ('help', 'python src/visualize.py --help-topic', 'command_visualize_2'), ('help', 'python src/visualize.py --help-params', 'help_params_option'), ('visualize', 'python src/visualize.py --task-dir runs/my_task/model --template default --output-dir runs/my_task/visualization_export --yes', 'command_visualize_3'), ('visualize', 'python src/visualize.py --engine matrix recover-dir --modelDir runs/my_task/model/checkpoints --paraDict runs/my_task/model/paraDict.pt --outputDir runs/my_task/visualization_export', 'command_visualize_4'), ('visualize', 'python src/visualize.py --engine matrix video --inputDir runs/my_task/visualization_export --output runs/my_task/visualization_export/videos/umap_training.mp4', 'command_visualize_5'), ('visualize', 'python src/visualize.py --task-dir runs/my_task/model --config src/common/resources/visualization/sequence.json --output-dir runs/my_task/visualization_export --yes', 'command_visualize_6'), ('visualize', 'python src/visualize.py --set "task_dir=runs/my_task/model" split=test target_mode=selected target_classes=[0,2] "output_dir=runs/my_task/visualization_export" --test-file "dataFiles/test.pt" --yes', 'command_visualize_set'), ('visualize', 'python src/visualize.py --model runs/my_task/model/bestStatDict.pt --parameters runs/my_task/model/paraDict.pt --template src/common/resources/visualization/sequence.json --output-dir runs/my_task/visualization_export --yes', 'command_visualize_parameters'), ('guided', 'python src/visualize.py --lang cn', 'command_visualize_7')]}


def command_for_language(command):
    """Make displayed examples retain the current interface language."""
    if '--lang ' in command:
        words = shlex.split(command)
        words[words.index('--lang') + 1] = get_language()
        return shlex.join(words)
    words = command.split(' ', 2)
    return ' '.join(words[:2]) + ' --lang ' + get_language() + (' ' + words[2] if len(words) > 2 else '')


def _show_input_file_examples(stage, category):
    """Show local input-file contracts alongside their operation commands."""
    if (stage, category) not in {('data', 'data'), ('train', 'train')}:
        return
    body = _t('input_files_' + stage + '_examples')
    lines = []
    for line in body.splitlines():
        prefix, marker, command = line.partition('python src/')
        lines.append(prefix + command_for_language(marker + command) if marker else line)
    print_help_panel(_t('input_files_' + stage + '_title'), '\n'.join(lines))


def show_commands(stage, language=None, *, category=None, interactive=False, trailing_blank=True):
    set_language(language)
    rows = COMMANDS[stage]
    categories = list(dict.fromkeys(item[0] for item in rows))
    labels = {name: _t('command_category_' + name) for name in categories}
    if interactive:
        while True:
            print('\n--- ' + _t('ui_configuration_command_categories') + ' ---')
            print_menu([
                *[(str(index), labels[name]) for index, name in enumerate(categories, 1)],
                ('b', _t('ui_configuration_back')),
                ('?', _t('matrix_help_browse_parameters')),
            ])
            print()
            answer = input(_t('config_choice_select_2')).strip().lower()
            if answer == 'b':
                return
            if answer.isdigit() and 1 <= int(answer) <= len(categories):
                name = categories[int(answer) - 1]
                lines = []
                for item in rows:
                    if item[0] == name:
                        lines.extend(('- ' + _t(item[2]), '  ' + command_for_language(item[1])))
                print_help_panel(labels[name], '\n'.join(lines))
                _show_input_file_examples(stage, name)
            elif answer == '?':
                configuration_help(stage, language)
        return
    selected = [item for item in rows if category is None or item[0] == category]
    if not selected:
        raise ValueError(_t('error_configuration_unknown_command_category') + str(category))
    headers = (_t('ui_configuration_command'), _t('ui_configuration_purpose'))
    sizes = column_widths(headers, [(command_for_language(item[1]), _t(item[2])) for item in selected])
    for name in categories:
        group = [item for item in selected if item[0] == name]
        if not group:
            continue
        print('\n' + '\n'.join(wrap(labels[name], terminal_width())))
        print(table(headers, [(command_for_language(item[1]), _t(item[2])) for item in group], sizes=sizes))
        _show_input_file_examples(stage, name)
    if trailing_blank:
        print()


def resolve_visual_options(args):
    path = getattr(args, 'visual_config', None)
    return (Path(path), {'parameters': read_json(path)}) if path else None


def run_matrix_training(config, *, assume_yes=False, language=None, overrides=(), show_command=False):
    set_language(language)
    from common.training import matrix_training as trainer
    trainer.load_trans()
    trainer.set_visual_language(get_language(), trainer.TRANS_MAP)
    trainer.set_umap_language(get_language(), trainer.TRANS_MAP)
    parser = trainer.get_dynamic_parser()
    loaded = vars(parser.parse_args(['--trainFile', '', '--valFile', '']))
    loaded.update(copy.deepcopy(config))
    loaded['lang'] = get_language()
    actions = trainer._training_parameter_actions()
    for key, value in assignments(overrides):
        loaded[key] = trainer._matrix_validate_edit(loaded, key, value, actions=actions)
    for key in ('checkpointChunks', 'updateMu', 'updateStd', 'zScoreNorm', 'pinOffload', 'wPerFeature', 'votePerComb'):
        value = loaded.get(key)
        if isinstance(value, str):
            if value.lower() not in {'true', 'false', '1', '0', 'y', 'n', 'yes', 'no'}:
                raise ValueError(_t('error_configuration_boolean', key=key))
            loaded[key] = value.lower() in {'true', '1', 'y', 'yes'}
    if isinstance(loaded.get('testFile'), str) and loaded['testFile'].lower() in {'none', 'null', ''}:
        loaded['testFile'] = None
    trainer._prepare_task_values(loaded)
    trainer._matrix_finalize_config(loaded)
    if show_command:
        trainer.show_training_command(loaded)
    if assume_yes or trainer._matrix_confirm(trainer._t('train_confirm')):
        result = trainer.execute_training(loaded)
        from common.output_paths import print_output_paths
        print_output_paths([loaded['outputDir']])
        return result
    from common.output_paths import OutputCancelled
    raise OutputCancelled


def _matrix_option_values(arguments):
    """Read only explicitly supplied native options when updating a JSON task."""
    from common.training import matrix_training as trainer
    trainer.load_trans()
    parser = trainer.get_dynamic_parser()
    for action in parser._actions:
        action.required = False
        action.default = argparse.SUPPRESS
    parser._defaults.clear()
    return vars(parser.parse_args(arguments))


def run_sequence_training(config, *, assume_yes=False, language=None, overrides=(), show_command=False):
    from common.training.settings import ConfigManager, validate_config, ConfigError
    from common.data_evaluation import set_language as set_runtime_language
    from common.training.sequence_training import run_training_config
    set_runtime_language(language)
    manager = ConfigManager(PROJECT_ROOT)
    loaded = merge(manager.initial(), config)
    loaded['paths']['project_root'] = '.'
    loaded['paths']['model_file'] = 'src/common/models/sequence.py'
    if overrides:
        loaded, _ = manager.apply_overrides(loaded, list(overrides))
    errors = validate_config(loaded)
    if errors:
        raise ConfigError('\n'.join(errors))
    path = manager.temporary_path('json_training')
    return run_training_config(manager, loaded, path, assume_yes=assume_yes, show_command=show_command)


def guided_json_training(engine, language):
    while True:
        try:
            _path, config = guided_json_input()
        except InterruptedError:
            return
        try:
            selected = engine_for(config, engine)
            runner = run_matrix_training if selected == 'matrix' else run_sequence_training
            return runner(config, language=get_language(), show_command=True)
        except (OSError, ValueError) as exc:
            print(format_exception(exc))


def _input(question, language, default=None):
    """Read a public workflow path in the training prompt format."""
    print('\n--- ' + question + ' ---')
    details = [_t('config_read_existing_file_file_path'),
               _t('config_read_text_leave_empty') if default is not None else _t('config_read_text_required')]
    if default is not None:
        details.append(_t('config_read_text_current_value_press_enter_keep_it', p0=relative_path(default)))
    print(_t('ui_prompt_details', question=question, details=_t('ui_detail_separator').join(details)))
    print_menu(_t('config_read_text_b_back_parameter_help') + '\n')
    while True:
        value = input('>> ').strip().strip('"\'')
        if value == '?':
            body = '\n'.join((
                _t('config_describe_parameter', p0=question),
                _t('config_describe_type', p0=_t('config_parameter_kind_path')),
                _t('config_describe_description', p0=question),
                _t('config_describe_current_value', p0=json.dumps(default, ensure_ascii=False)),
                '', _t('config_directory_location_help_current_location', p0=str(Path.cwd().resolve())),
            ))
            if question == _t('ui_configuration_trained_task_directory'):
                body += '\n\n' + _t('workflow_task_directory_help')
            print_help_panel(_t('config_read_text_current_input_instructions'), body)
            continue
        if value.lower() == 'b':
            raise InterruptedError
        return value if value else default


def guided_json_input():
    """Read a valid configuration with the shared back and help controls."""
    while True:
        path = _input(_t('ui_configuration_json_configuration_path'), get_language())
        if not path:
            print(_t('workflow_required_field', field='config'))
            continue
        try:
            return path, read_json(path)
        except (OSError, ValueError) as exc:
            print(format_exception(exc))


def resolve_action_settings(args, config, stage):
    """Merge operation JSON with explicit options and KEY=VALUE assignments."""
    explicit_device = getattr(args, 'device', None)
    document = copy.deepcopy(config or {})
    if isinstance(document.get(stage), dict):
        document = document[stage]
    aliases = {
        'task_dir': 'task_dir', 'task-dir': 'task_dir',
        'test_file': 'test_file', 'test-file': 'test_file',
        'testFile': 'test_file', 'evaluation_output': 'evaluation_output',
        'output_dir': 'evaluation_output' if stage == 'predict' else 'output_dir',
        'output-dir': 'evaluation_output' if stage == 'predict' else 'output_dir',
        'validation_file': 'validation_file', 'train_file': 'train_file',
        'trainFile': 'train_file', 'valFile': 'validation_file',
        'data_file': 'data_file', 'model_type': 'model_type',
        'model': 'model_file', 'model_file': 'model_file',
        'paraDict': 'parameter_file', 'parameters': 'parameter_file', 'parameter_file': 'parameter_file',
        'template': 'template',
        'engine': 'engine',
        'device': 'device',
    }
    for key, dest in aliases.items():
        if key in document and not isinstance(document[key], dict):
            value = document.pop(key)
            if getattr(args, dest, None) is None:
                setattr(args, dest, value)
    pending = []
    for key, value in assignments(args.overrides):
        if key in aliases:
            setattr(args, aliases[key], value)
        else:
            pending.append(key + '=' + json.dumps(value, ensure_ascii=False))
    args.parameter_overrides = pending
    if explicit_device is not None:
        args.device = explicit_device
    normalize_paths(vars(args))
    normalize_paths(document)
    return document


def _confirm_action(args, stage, *, show_command=False):
    if show_command:
        arguments = ['--lang', get_language(), '--task-dir', args.task_dir]
        for name in ('engine', 'device', 'test_file', 'evaluation_output', 'output_dir',
                     'validation_file', 'train_file', 'template', 'data_file', 'split',
                     'model_type', 'model_file', 'parameter_file'):
            value = getattr(args, name, None)
            if value is not None:
                flag = {'model_file': '--model', 'parameter_file': '--parameters'}.get(
                    name, '--' + name.replace('_', '-'))
                arguments += [flag, str(value)]
        if getattr(args, 'best_only', False):
            arguments.append('--best-only')
        if args.config:
            arguments += ['--config', args.config]
        if args.overrides:
            arguments += ['--set', *args.overrides]
        print(_t('cmd_header') + '\n' + command(stage, [*arguments, '--yes']))
    if args.yes:
        return True
    from common.training.settings import _yes_no
    if not _yes_no(_t('workflow_confirm_' + stage), True):
        from common.output_paths import OutputCancelled
        raise OutputCancelled
    return True


def require_data_path(value, key, args):
    """Use a recorded path without prompting unless the path is missing."""
    if value and resolve_input_path(value).is_file():
        return relative_path(resolve_input_path(value))
    if args.yes:
        raise FileNotFoundError(_t('workflow_data_missing', field=key, path=value or 'null'))
    while True:
        entered = _input(_t('workflow_data_file', field=key), get_language(), value)
        if entered and Path(entered).expanduser().is_file():
            return relative_path(Path(entered).resolve())
        print(_t('workflow_data_missing', field=key, path=entered or 'null'))


def verify_model_type(config, requested):
    actual = config.get('model', {}).get('type') if isinstance(config.get('model'), dict) else 'matrix'
    if requested and requested != actual:
        raise ValueError(_t('workflow_model_type_mismatch', requested=requested, actual=actual))
    return actual


def saved_split_path(config, split):
    """Select a registered split; standard prepared data use sibling val.pt/test.pt."""
    if isinstance(config.get('model'), dict):
        data = config.get('data', {})
        validation, test = data.get('validation_path'), data.get('test_path')
    else:
        validation, test = config.get('valFile'), config.get('testFile')
        if config.get('data_dir'):
            validation = validation or str(Path(config['data_dir']) / 'val.pt')
            test = test or str(Path(config['data_dir']) / 'test.pt')
    if split == 'validation':
        return validation
    if test:
        return test
    # Training may deliberately omit Test evaluation while retaining the standard Val path.
    if validation and Path(validation).name == 'val.pt':
        return str(Path(validation).with_name('test.pt'))
    return None


def run_prediction(args, config=None, *, show_command=False):
    parameters = load_model_parameters(Path(args.task_dir) / MODEL_PARAMETER_FILE)
    if parameters.get('engine') not in {'matrix', 'sequence'}:
        raise ValueError(_t('error_configuration_configuration_and_engine_differ'))

    try:
        source = read_task_config(Path(args.task_dir) / MODEL_PARAMETER_FILE)
    except ValueError:
        if not config:
            raise
        source = copy.deepcopy(config)
    engine = engine_for(source, args.engine)
    verify_model_type(source, getattr(args, 'model_type', None))
    # Prediction uses this host, not the device retained from training. Explicit overrides follow.
    if engine == 'matrix':
        source['device'] = 'auto'
    else:
        source.setdefault('runtime', {})['device'] = 'auto'
    merge(source, config or {})
    if engine == 'matrix':
        from common.training import matrix_training as trainer
        trainer.load_trans()
        set_language(get_language())
        actions = trainer._training_parameter_actions()
        for key, value in assignments(getattr(args, 'parameter_overrides', ())):
            source[key] = trainer._matrix_validate_edit(source, key, value, actions=actions)
        if getattr(args, 'device', None) is not None:
            source['device'] = args.device
        if args.test_file:
            source['testFile'] = None if args.test_file.lower() in {'none', 'null'} else args.test_file
        if not args.test_file:
            source['testFile'] = saved_split_path(source, getattr(args, 'split', 'test'))
        source['testFile'] = require_data_path(source.get('testFile'), 'test_file', args)
        args.test_file = source['testFile']
        from common.output_paths import default_stage_output
        args.evaluation_output = args.evaluation_output or relative_path(default_stage_output(args.task_dir, 'evaluation_export'))
        if _confirm_action(args, 'predict', show_command=show_command):
            return trainer.evaluate_existing(args.task_dir, evaluation_cfg=source, output_dir=args.evaluation_output, split=getattr(args, 'split', 'test'))
        return None
    from common.training.settings import ConfigManager
    from common.data_evaluation import set_language as set_runtime_language
    from common.training.sequence_training import evaluate_existing
    set_runtime_language(get_language())
    manager = ConfigManager(PROJECT_ROOT)
    # Saved inference snapshots need not contain interactive draft bookkeeping.
    source.setdefault('draft_state', {})
    if getattr(args, 'parameter_overrides', None):
        source, _ = manager.apply_overrides(source, args.parameter_overrides)
    if getattr(args, 'device', None) is not None:
        source['runtime']['device'] = args.device
    if show_command and not args.yes and not config:
        from common.training.settings import _select_metrics
        source['evaluation']['metrics'] = _select_metrics(source['task']['type'])
        args.overrides = [*args.overrides, 'evaluation.metrics=' + json.dumps(source['evaluation']['metrics'])]
    source['data']['test_path'] = require_data_path(args.test_file or saved_split_path(source, getattr(args, 'split', 'test')), 'test_file', args)
    args.test_file = source['data']['test_path']
    from common.output_paths import default_stage_output
    args.evaluation_output = args.evaluation_output or relative_path(default_stage_output(args.task_dir, 'evaluation_export'))
    if not _confirm_action(args, 'predict', show_command=show_command):
        return None
    return evaluate_existing(manager, Path(args.task_dir).resolve(), assume_yes=True,
                             test_path=Path(args.test_file), output_dir=Path(args.evaluation_output),
                             config_overrides=source, split=getattr(args, 'split', 'test'))


def run_sequence_visualization(args, visual_config=None):
    from common.data_evaluation import DataPipeline, set_language as set_runtime_language
    from common.training.settings import ConfigManager, validate_visual_style
    from common.training.runtime import _load_model_for_action
    from common.visualization.sequence import VisualizationRuntime
    set_runtime_language(get_language())
    manager = ConfigManager(PROJECT_ROOT)
    task = Path(args.task_dir).resolve()
    parameters_path = Path(getattr(args, 'parameter_file', None) or task / MODEL_PARAMETER_FILE)
    weights_path = Path(getattr(args, 'model_file', None) or task / BEST_WEIGHT_FILE)
    config = manager.load(parameters_path)
    config.setdefault('runtime', {})['device'] = 'auto'
    if engine_for(config, args.engine) != 'sequence':
        raise ValueError(_t('error_configuration_use_the_matrix_visualization_operations'))
    verify_model_type(config, getattr(args, 'model_type', None))
    settings = read_json(PROJECT_ROOT / 'src/common/resources/visualization/sequence.json')
    merge(settings, config.get('visualization', {}))
    template = getattr(args, 'template', None)
    if template and template != 'default':
        merge(settings, read_json(template))
    document = copy.deepcopy(visual_config or {})
    for key in ('data', 'runtime', 'evaluation'):
        if isinstance(document.get(key), dict):
            merge(config[key], document.pop(key))
    display = document.pop('visualization', document)
    unknown = set(display) - set(settings)
    if unknown:
        raise ValueError(_t('workflow_unknown_field', field=', '.join(sorted(unknown))))
    merge(settings, display)
    config['visualization'] = settings
    vis = config['visualization']
    if getattr(args, 'token_umap', False):
        vis['token_umap_enabled'] = True
    if getattr(args, 'token_color_by', None):
        vis['token_umap_color_by'] = args.token_color_by
    if getattr(args, 'token_position_mode', None):
        vis['token_umap_position_mode'] = args.token_position_mode
    if getattr(args, 'token_position_bins', None) is not None:
        vis['token_umap_position_bins'] = args.token_position_bins
    if getattr(args, 'token_projection_reference', None):
        vis['token_umap_projection_reference'] = args.token_projection_reference
    if getattr(args, 'token_stage', None) is not None:
        vis['token_umap_stage_index'] = args.token_stage
    if getattr(args, 'token_sample_count', None) is not None:
        vis['token_umap_max_samples'] = args.token_sample_count
    if getattr(args, 'token_sample_seed', None) is not None:
        vis['token_umap_sample_seed'] = args.token_sample_seed
    if getattr(args, 'token_checkpoint_dir', None) is not None:
        vis['token_umap_checkpoint_dir'] = args.token_checkpoint_dir
    if getattr(args, 'token_max_checkpoints', None) is not None:
        vis['token_umap_max_checkpoints'] = args.token_max_checkpoints
    if getattr(args, 'token_umap_video', False):
        vis['token_umap_video'] = True
        vis['token_umap_movie_enabled'] = True
    if getattr(args, 'token_umap_gif', False):
        vis['token_umap_gif'] = True
        vis['token_umap_movie_gif_enabled'] = True
    if getattr(args, 'token_video_fps', None) is not None:
        vis['token_umap_video_fps'] = args.token_video_fps
        vis['token_umap_movie_fps'] = args.token_video_fps
    if getattr(args, 'no_progress', False):
        vis['token_umap_progress'] = False
        vis['token_umap_progress_enabled'] = False
        vis['token_umap_movie_progress_bar'] = False
    for name, key in (('train_file', 'train_path'), ('validation_file', 'validation_path'),
                      ('test_file', 'test_path')):
        if getattr(args, name, None):
            config['data'][key] = getattr(args, name)
    for key, value in assignments(getattr(args, 'parameter_overrides', args.overrides)):
        path = key if key.startswith(('visualization.', 'data.', 'runtime.', 'evaluation.')) else 'visualization.' + key
        config, _ = manager.apply_overrides(config, [path + '=' + json.dumps(value, ensure_ascii=False)])
    if getattr(args, 'device', None) is not None:
        config['runtime']['device'] = args.device
    validate_visual_style(config['visualization'].get('style'))
    config['visualization']['enabled'] = True
    if getattr(args, 'split', None):
        config['visualization']['split'] = args.split
    split = config['visualization'].get('split', 'val')
    split = 'val' if split == 'validation' else split
    selected = ['train', 'val', 'test'] if split == 'all' else [split]
    if split == 'all' and not config['data'].get('test_path'):
        selected.remove('test')
    if getattr(args, 'data_file', None):
        if len(selected) != 1:
            raise ValueError(_t('workflow_visual_data_single_split'))
        key = 'validation_path' if split == 'val' else split + '_path'
        config['data'][key] = args.data_file
    for name in selected:
        key = 'validation_path' if name == 'val' else name + '_path'
        config['data'][key] = require_data_path(config['data'].get(key), key, args)
        option = 'validation_file' if name == 'val' else name + '_file'
        setattr(args, option, config['data'][key])
    from common.output_paths import default_stage_output
    output = Path(args.output_dir or default_stage_output(task, 'visualization_export')).resolve()
    args.output_dir = relative_path(output)
    if not _confirm_action(args, 'visualize', show_command=getattr(args, 'show_command', False)):
        return None
    from common.training.runtime import resolve_device, configure_precision
    _, bundle, built = _load_model_for_action(config, weights_path, visualization_splits=selected)
    device = resolve_device(config['runtime']['device'])
    precision = configure_precision(config, device)
    model = built.model.to(device).eval()
    if config['visualization'].get('token_umap_enabled'):
        if split not in {'train', 'val', 'test'}:
            raise ValueError('token UMAP requires one split: train, val, or test')
        from common.visualization.token_umap import run_token_umap
        return run_token_umap(
            model=model, bundle=bundle, config=config, output_dir=output,
            weights_path=weights_path, task_dir=task, split=split,
            checkpoint_dir=(config['visualization'].get('token_umap_checkpoint_dir') or None),
            max_checkpoints=(int(config['visualization'].get('token_umap_max_checkpoints', 0)) or None),
            sample_count=int(config['visualization'].get('token_umap_max_samples', 12)),
            sample_seed=int(config['visualization'].get('token_umap_sample_seed', 42)),
            sample_indices=config['visualization'].get('token_umap_sample_indices', []),
            color_by=str(config['visualization'].get('token_umap_color_by', 'sample')),
            position_mode=str(config['visualization'].get('token_umap_position_mode', 'region')),
            position_bins=int(config['visualization'].get('token_umap_position_bins', 8)),
            position_indices=config['visualization'].get('token_umap_position_indices', []),
            stage_index=int(config['visualization'].get('token_umap_stage_index', -1)),
            projection_reference=str(config['visualization'].get('token_umap_projection_reference', 'final')),
            max_tokens=int(config['visualization'].get('token_umap_max_tokens', 5000)),
            max_landmarks=int(config['visualization'].get('token_umap_max_landmarks', 512)),
            progress_enabled=bool(config['visualization'].get('token_umap_progress', True) and
                                  config['visualization'].get('token_umap_progress_enabled', True)),
            video=bool(config['visualization'].get('token_umap_movie_enabled', False) or
                       config['visualization'].get('token_umap_video', False)),
            gif=bool(config['visualization'].get('token_umap_movie_gif_enabled', False) or
                     config['visualization'].get('token_umap_gif', False)),
            fps=float(config['visualization'].get('token_umap_movie_fps',
                                                  config['visualization'].get('token_umap_video_fps', 6.0))),
            ffmpeg_path=str(config['visualization'].get('token_umap_ffmpeg_path', 'ffmpeg')),
        )
    runtime = SimpleNamespace(output_dir=output, visualization_dir=output,
                              independent_visualization=True)
    renderer = VisualizationRuntime(config, bundle, runtime, device, precision.autocast)
    if config.get('task', {}).get('type') == 'multi_label':
        # Never search thresholds on Test or use an uncalibrated default when
        # training recorded validation_global threshold calibration.
        parameters = load_model_parameters(parameters_path)
        record = parameters.get('evaluation_metadata', {}).get('threshold', {})
        threshold_mode = config.get('evaluation', {}).get('threshold', {}).get('mode')
        if threshold_mode == 'validation_global':
            if (not isinstance(record, dict) or record.get('mode') != 'validation_global'
                    or not isinstance(record.get('value'), (int, float))):
                raise ValueError(_t('prediction_threshold_missing'))
            renderer.threshold = float(record['value'])
        elif isinstance(record, dict) and record.get('value') is not None:
            renderer.threshold = float(record['value'])
        if not 0 <= renderer.threshold <= 1:
            raise ValueError(_t('workflow_threshold_invalid'))
    # Original process model states are read in place; no model training is run.
    history = (task.parent if task.name == 'model' else task) / 'visualization_export/replay_states'
    if not history.is_dir():
        history = task / 'visualization_export/replay_states'
    if not history.is_dir():
        history = task / 'visualization/replay_states'
    if not history.is_dir():
        history = task / 'checkpoints'
    renderer.replay_dir = history
    renderer.process_dir = task / 'checkpoints'
    if getattr(args, 'best_only', False):
        renderer.replay_dir = None
        renderer.process_dir = None
    # Keep the user's training states intact during this independent export.
    renderer.cfg['keep_replay_checkpoints'] = True
    import torch
    checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)
    result = renderer.finalize(model, checkpoint.get('best_epoch', checkpoint.get('epoch')))
    args.output_dir = relative_path(renderer.root)
    from common.output_paths import print_output_paths
    print_output_paths([renderer.root])
    return result


def run_matrix_visualization(args, visual_config=None):
    """Resolve recorded matrix data paths and call the existing UMAP renderer."""
    from common.visualization import cli as umap_cli
    from common.visualization.settings import get_template
    parameters = Path(getattr(args, 'parameter_file', None) or Path(args.task_dir) / MODEL_PARAMETER_FILE)
    weights = Path(getattr(args, 'model_file', None) or Path(args.task_dir) / BEST_WEIGHT_FILE)
    source = read_task_config(parameters)
    verify_model_type(source, getattr(args, 'model_type', None))
    train = require_data_path(getattr(args, 'train_file', None) or source.get('trainFile'), 'train_file', args)
    validation = require_data_path(args.validation_file or source.get('valFile'), 'validation_file', args)
    args.train_file, args.validation_file = train, validation
    template = getattr(args, 'template', None) or 'default'
    settings = copy.deepcopy(get_template(template))
    merge(settings, (visual_config or {}).get('visualization', visual_config or {}))
    native_values = {'device': 'auto', 'dtype': source.get('dtype', 'float32'),
                     'batchSize': source.get('batchSize', 32), 'name': 'current', 'randomState': 42}
    for key, value in assignments(getattr(args, 'parameter_overrides', args.overrides)):
        key = key.removeprefix('visualization.')
        if key in native_values:
            native_values[key] = value
            continue
        mapped = umap_cli.cli_overrides_from_args({key: value})
        if mapped:
            settings.update(mapped)
        elif key in settings:
            settings[key] = value
        else:
            raise ValueError(_t('workflow_unknown_field', field=key))
    from common.output_paths import default_stage_output
    if getattr(args, 'device', None) is not None:
        native_values['device'] = args.device
    output = args.output_dir or relative_path(default_stage_output(args.task_dir, 'visualization_export'))
    args.output_dir = output
    if not _confirm_action(args, 'visualize', show_command=getattr(args, 'show_command', False)):
        return None
    with tempfile.TemporaryDirectory(prefix='landmark_visual_') as directory:
        path = write_json(Path(directory) / 'settings.json', settings)
        native = umap_cli.build_parser().parse_args([
            'recover', '--model', str(weights), '--paraDict', str(parameters),
            '--train', train, '--val', validation, '--visual-config', str(path),
            '--outputDir', output, '--modelMode', source.get('modelMode', 'dense'),
            '--device', native_values['device'], '--dtype', native_values['dtype'],
            '--batchSize', str(native_values['batchSize']), '--name', str(native_values['name']),
            '--randomState', str(native_values['randomState']),
        ])
        native.applyZscore = bool(source.get('zScoreNorm', False))
        result = umap_cli.render_one(native)
        if result:
            from common.output_paths import print_output_paths
            print_output_paths([native.outputDir])
        return result


def run_legacy_visualization(args, arguments, config):
    """Preserve native UMAP operations while sharing JSON and --set overrides."""
    from common.visualization import cli as umap_cli
    from common.visualization.settings import get_template
    values = list(arguments)
    if getattr(args, 'device', None) is not None:
        values += ['--device', args.device]
    for flag, value in (('--model', args.model_file), ('--paraDict', args.parameter_file),
                        ('--outputDir', args.output_dir), ('--template', args.template),
                        ('--train', args.train_file), ('--val', args.validation_file)):
        if value is not None:
            values += [flag, str(value)]
    native_parser = umap_cli.build_parser()
    native = native_parser.parse_args(['--lang', get_language(), *values])
    native._argv = values
    settings = copy.deepcopy(get_template(getattr(native, 'template', 'default')))
    merge(settings, (config or {}).get('visualization', config or {}))
    for key, value in assignments(args.parameter_overrides):
        key = key.removeprefix('visualization.')
        if hasattr(native, key):
            setattr(native, key, value)
        else:
            mapped = umap_cli.cli_overrides_from_args({key: value})
            if mapped:
                settings.update(mapped)
            elif key in settings:
                settings[key] = value
            else:
                raise ValueError(_t('workflow_unknown_field', field=key))
    if getattr(args, 'device', None) is not None:
        native.device = args.device
    with tempfile.TemporaryDirectory(prefix='landmark_visual_') as directory:
        if native.cmd != 'video':
            native.visual_config = str(write_json(Path(directory) / 'settings.json', settings))
        if umap_cli.prepare_visual_arguments(native, native_parser) is False:
            return 0
        result = native.func(native)
        if result and native.cmd in {'recover', 'recover-dir', 'video'}:
            from common.output_paths import print_output_paths
            print_output_paths([Path(result).parent if native.cmd == 'video' else native.outputDir])
    return result if isinstance(result, int) else 0


class _ParameterOverrideAction(argparse.Action):
    """Accept a long field option through the existing JSON override path."""

    def __call__(self, parser, namespace, values, option_string=None):
        current = list(getattr(namespace, self.dest, None) or [])
        current.append(option_string[2:] + '=' + values)
        setattr(namespace, self.dest, current)


def base_parser(stage, language=None, engine=None):
    """Declare interface options shared by the public stage parsers."""
    parser = ArgumentParser(prog='python src/' + stage + '.py', allow_abbrev=False)
    parser.reference_stage = stage
    parser.reference_engine = engine
    parser.add_argument('--lang', choices=('en', 'cn'), default=get_language(), help=_t('help_interface_lang'))
    parser.add_argument('--engine', choices=('matrix', 'sequence'), help=argparse.SUPPRESS if stage == 'data' else _t('ui_configuration_model_implementation_training_json_identifies_it_automatical'))
    parser.add_argument('--config', help=_t('ui_training_configuration_file' if stage == 'train'
                                          else 'ui_configuration_json_configuration_path'))
    parser.add_argument('--set', dest='overrides', nargs='+', action='extend', default=[], metavar='KEY=VALUE', help=_t('ui_configuration_override_one_or_more_json_parameters'))
    parser.add_argument('--yes', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--help-topic', nargs='?', const='cli', choices=('cli',), help=_t('ui_configuration_show_this_stage_s_operation_commands'))
    parser.add_argument('--help-params', nargs='?', const='all', metavar='CATEGORY', help=_t('help_params_option'))
    return parser


def add_field_options(parser, stage, engine=None):
    """Route structured long options through the established override validator."""
    if engine != 'matrix':
        for row in parameter_metadata(stage).get('sequence', []):
            parser.add_argument(option_name(row['name']), dest='overrides',
                action=_ParameterOverrideAction, default=argparse.SUPPRESS,
                metavar='VALUE', help=argparse.SUPPRESS)


def parse_arguments(stage, argv, build_parser):
    """Set session language before parsing or importing runtime dependencies."""
    argv = list(sys.argv[1:] if argv is None else argv)
    selected = language_from_args(argv)
    if selected in {'en', 'cn'}:
        set_language(selected)
    pre_class = ArgumentParser if get_language() == 'cn' else argparse.ArgumentParser
    pre = pre_class(add_help=False, allow_abbrev=False)
    pre.add_argument('--lang', choices=('en', 'cn'), default=get_language())
    pre.add_argument('--engine', choices=('matrix', 'sequence'))
    early, _ = pre.parse_known_args(argv)
    set_language(early.lang)
    parser = build_parser(early.lang, early.engine)
    parser.help_factory = lambda: build_parser(get_language(), early.engine)
    args, remaining = parser.parse_known_args(argv)
    args.lang = early.lang
    normalize_paths(vars(args))
    return args, remaining, parser


def register_pickle_modules(dataset, model=None):
    """Resolve historical PT class names after implementation relocation."""
    from types import ModuleType

    modules = {
        'dataProcess': dataset, 'dataset_processing': dataset,
        'data.dataset_processing': dataset, 'common.datasets.dataset_processing': dataset, 'common.datasets.tensor_processing': dataset, 'common.datasets.dataset_processing': dataset,
        'common.datasets.tensor_processing': dataset,
    }
    if model is not None:
        modules.update({'repo3_3': model, 'models.matrix': model})
    for name, module in modules.items():
        sys.modules.setdefault(name, module)
        if '.' in name:
            package_name, attribute = name.rsplit('.', 1)
            package = sys.modules.setdefault(package_name, ModuleType(package_name))
            if not hasattr(package, '__path__'):
                package.__path__ = []
            setattr(package, attribute, module)


def entry(main, argv=None):
    """Apply consistent public error handling to one workflow."""
    try:
        with terminal_warnings():
            return main(argv)
    except (KeyboardInterrupt, EOFError):
        print()
        return 130
    except Exception as exc:
        if get_language() != 'cn' and not isinstance(exc, (OSError, ValueError, TypeError, ImportError, RuntimeError)):
            raise
        import traceback
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        return 1
