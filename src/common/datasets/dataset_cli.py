#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Command-line and guided dataset processing.

Responsibilities
----------------
- Collect and validate reversible CSV and tensor preparation steps.
- Call shared processing functions without duplicating numerical conversion.
"""

from common.cli_help import format_exception, language as get_language, set_language as set_ui_language, t as _translate, register_messages, input_aliases, print_menu, print_heading
import argparse
import csv
import pickle
import os
import sys
sys.dont_write_bytecode = True  # Keep runtime import caches out of the source tree.
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRANSLATIONS_FILE = PROJECT_ROOT / "src" / "common" / "translations.json"


# ==========================
# Startup Loading Notice
# ==========================
# Read only the language catalog before importing dataset dependencies so a
# long first import is visible in both interactive and command-line runs.
def _startup_loading_notice(key):
    if not any(value in sys.argv[1:] for value in ('-h', '--help', '-help')):
        print(_translate(key), flush=True)


_startup_loading_notice('matrix_data_loading_required_libs')

import pandas as pd
import numpy as np

# ==========================
# Language Catalog and Original Index Handling
# ==========================
TRANS_MAP = {}


def load_trans():
    global TRANS_MAP
    try:
        path = TRANSLATIONS_FILE
        from common.cli_help import load_catalog
        TRANS_MAP = load_catalog(path)
    except FileNotFoundError:
        print(_t('matrix_data_config_missing').format(path=path))
        TRANS_MAP = {}
    except json.JSONDecodeError as e:
        print(_t('matrix_data_config_invalid').format(error=format_exception(e)))
        TRANS_MAP = {}
    except Exception as e:
        print(_t('matrix_data_config_error').format(error=format_exception(e)))
        TRANS_MAP = {}


def sync_shuffle_indices(shuffleIdx, removed_rows):
    if not shuffleIdx or not removed_rows:
        return shuffleIdx
    
    removed_set = set(removed_rows)
    
    filtered = [i for i in shuffleIdx if i not in removed_set]
    
    
    
    new_idx = []
    removed_sorted = sorted(removed_rows)
    for i in filtered:
        offset = sum(1 for r in removed_sorted if r < i)
        new_idx.append(i - offset)
    
    print(_t("idx_sync_info").format(len(shuffleIdx), len(new_idx)))
    return new_idx


def _t(key, fallback=None, **values):
    return _translate(key, **values)


# ==========================
# Contextual Data-Tool Help
# ==========================
# The conversion workflow shares prompt and validation rules. Help
# is displayed only on request and never changes dataset processing results.
def _data_help_panel(title, body):
    from common.cli_help import print_help_panel
    print_help_panel(title, body)


_DATA_PARAMETER_SPECS = {'option': ('input', 'choice', 'matrix_data_help_option', '-op, --option'), 'inputFile': ('input', 'path', 'matrix_data_help_inputFile', '-i, --inputFile'), 'excludeFile': ('input', 'path', 'matrix_data_help_excludeFile', '-ex, --excludeFile'), 'applyLog1p': ('input', 'boolean', 'matrix_data_help_applyLog1p', '-log, --applyLog1p'), 'modelType': ('input', 'choice', 'matrix_data_help_modelType', '-t, --modelType'), 'labelName': ('input', 'text', 'matrix_data_help_labelName', '-l, --labelName'), 'colConflictChoice': ('input', 'choice', 'matrix_data_help_colConflictChoice', '-col, --colConflictChoice'), 'rowConflictChoice': ('input', 'choice', 'matrix_data_help_rowConflictChoice', '-row, --rowConflictChoice'), 'outputFileNum': ('output', 'integer', 'matrix_data_help_outputFileNum', '-num, --outputFileNum'), 'valScale': ('output', 'list', 'matrix_data_help_valScale', '-v, --valScale'), 'outputDir': ('output', 'path', 'matrix_data_help_outputDir', '-od, --outputDir'), 'naming_mode': ('output', 'choice', 'matrix_data_help_naming_mode', None), 'outputFileName': ('output', 'list', 'matrix_data_help_outputFileName', '-o, --outputFileName'), 'shuffleIdx': ('output', 'path', 'matrix_data_help_shuffleIdx', '-s, --shuffleIdx'), 'seed': ('output', 'integer', 'matrix_data_help_seed', '--seed'), 'inspectFeatures': ('output', 'boolean', 'matrix_data_help_inspect_features', '--no-inspect-features'), 'inputFormat': ('input', 'choice', 'guided_help_input_format', '--input-format'), 'sourceType': ('input', 'choice', 'data_tensor_help_source_type', '--source-type'), 'labelFile': ('input', 'path', 'data_tensor_help_label_file', '--label-file'), 'archiveMember': ('input', 'text', 'data_source_archive_member', '--archive-member'), 'featureField': ('input', 'text', 'data_tensor_help_feature_field', '--feature-field'), 'labelField': ('input', 'text', 'data_tensor_help_label_field', '--label-field'), 'fileColumn': ('input', 'text', 'data_tensor_help_file_column', '--file-column'), 'inputLayout': ('input', 'choice', 'data_tensor_help_input_layout', '--input-layout'), 'imageMode': ('input', 'choice', 'data_tensor_help_image_mode', '--image-mode'), 'imageSize': ('input', 'list', 'data_tensor_help_image_size', '--image-size'), 'imageScale': ('input', 'choice', 'data_tensor_help_image_scale', '--image-scale'), 'confirm': ('output', 'choice', 'matrix_data_help_confirm', None)}


def _data_parameter_default(name):
    defaults = {
        'option': '1', 'applyLog1p': False, 'outputFileNum': 3, 'seed': 42, 'valScale': '0.15,0.15', 'outputFileName': 'train,val,test',
        'modelType': 'cls', 'labelName': 'target',
        'colConflictChoice': 'k', 'rowConflictChoice': 'k',
        'outputDir': get_default_output_dir(),
        'inspectFeatures': True,
        'inputFormat': 'BLD', 'sourceType': 'array', 'labelFile': None, 'archiveMember': None,
        'featureField': 'x', 'labelField': 'y', 'fileColumn': 'file', 'inputLayout': 'BLD',
        'imageMode': 'RGB', 'imageSize': None, 'imageScale': 'none', 'confirm': '',
    }
    return defaults.get(name)


def _data_parameter_detail(name, values=None):
    """Display one setting with its active value and path location."""
    _group, kind, description, cli = _DATA_PARAMETER_SPECS[name]
    current = values[name] if values is not None and name in values else _data_parameter_default(name)
    if name == 'inputLayout' and (values is None or name not in values):
        current = (values or {}).get('inputFormat', 'BLD')
    current_text = json.dumps(display_path(current), ensure_ascii=False, default=str)
    lines = [
        _t('matrix_data_help_field_name').format(name=name),
        _t('matrix_data_help_field_type').format(kind=_t('matrix_data_type_' + kind)),
        _t('matrix_parameter_description').format(description=_t(description)),
        _t('matrix_parameter_current_value').format(value=current_text),
    ]
    options = {
        'option': ('1', '2'), 'modelType': ('cls', 'reg'),
        'colConflictChoice': ('k', 'r'), 'rowConflictChoice': ('k', 'r'),
        'naming_mode': ('1', '2', '3'),
        'inputFormat': ('BF', 'BLD', 'BCHW'), 'sourceType': ('array', 'images', 'sequences'),
        'inputLayout': {'BF': ('BF',), 'BLD': ('BLD', 'BDL'), 'BCHW': ('BCHW', 'BHWC', 'BHW')}.get((values or {}).get('inputFormat', 'BLD')),
        'imageMode': ('RGB', 'L'), 'imageScale': ('none', 'unit'),
        'confirm': ('y', 'n'),
    }.get(name)
    if options:
        lines.append(_t('matrix_parameter_optional').format(values=' / '.join(options)))
    lines.append(_t('matrix_data_help_field_cli').format(cli=cli or _t('matrix_data_help_interactive_only')))
    if kind == 'path':
        lines.append('')
        lines.append(_t('matrix_parameter_current_location').format(path=str(Path.cwd().resolve())))
    _data_help_panel(_t('matrix_data_help_parameter_title').format(name=name), '\n'.join(lines))


def _data_parameter_rows(names, values=None):
    """Render category contents with current value, type, purpose, and CLI flag."""
    from common.cli_help import indent_help_text
    rows = []
    for name in names:
        _group, kind, description, cli = _DATA_PARAMETER_SPECS[name]
        current = values[name] if values is not None and name in values else _data_parameter_default(name)
        rows.append(f'- {name} = {json.dumps(display_path(current), ensure_ascii=False, default=str)}')
        rows.append(indent_help_text(_t('matrix_parameter_summary_type').format(
            kind=_t('matrix_data_type_' + kind), description=_t(description))))
        rows.append(indent_help_text(_t('matrix_parameter_summary_cli').format(
            flags=cli or _t('matrix_data_help_interactive_only'))))
    return '\n'.join(rows)


def _data_parameter_catalog():
    groups = ('input', 'output')
    while True:
        print_heading(_t('matrix_help_browse_parameters'))
        choices = ('all', *groups)
        menu_rows = []
        for index, group in enumerate(choices, 1):
            label = (_t('matrix_parameter_all') if group == 'all'
                     else _t('matrix_data_help_group_' + group))
            menu_rows.append((str(index), label))
        menu_rows.append(_t('matrix_prompt_nav'))
        print_menu(menu_rows)
        choice = input(_t('matrix_data_help_select_prompt')).strip().lower()
        if choice == 'b':
            return
        if choice == '?':
            _data_help_panel(_t('matrix_help_browse_parameters'),
                             _t('matrix_data_help_catalog_instruction'))
            continue
        if choice.isdigit() and 1 <= int(choice) <= len(choices):
            group = choices[int(choice) - 1]
            names = [name for name, (category, *_rest) in _DATA_PARAMETER_SPECS.items()
                     if group == 'all' or category == group]
            title = (_t('matrix_parameter_all') if group == 'all'
                     else _t('matrix_data_help_group_' + group))
            _data_help_panel(title, _data_parameter_rows(names))
            return
        print(_t('invalid_choice'))


def _data_parameter_query():
    while True:
        query = input(_t('matrix_data_help_query_prompt')).strip().lower()
        if query == 'b':
            return
        if query == '?':
            _data_help_panel(_t('matrix_data_help_parameter_query'), _t('matrix_data_help_query_instruction'))
            continue
        if not query:
            continue
        exact = next((name for name in _DATA_PARAMETER_SPECS if name.lower() == query), None)
        if exact:
            _data_parameter_detail(exact)
            return
        matches = [name for name, (_group, _kind, description, cli) in _DATA_PARAMETER_SPECS.items()
                   if query in name.lower() or query in _t(description).lower() or
                   (cli and query in cli.lower())]
        if not matches:
            print(_t('matrix_data_help_no_match'))
            continue
        if len(matches) == 1:
            _data_parameter_detail(matches[0])
            return
        print(_t('matrix_parameter_matches_found').format(count=len(matches)))
        for name in matches:
            print('- ' + name + ': ' + _t(_DATA_PARAMETER_SPECS[name][2]))
        print(_t('matrix_parameter_query_exact'))
        return


def _show_data_help(topic=None, prompt=None, values=None):
    if topic:
        if topic == 'status':
            _data_help_panel(_t('data_inspection_file_title'), '\n'.join((
                _t('data_inspection_file_help'),
                _t('matrix_parameter_current_location').format(path=str(Path.cwd().resolve())),
            )))
            return
        if topic in _DATA_PARAMETER_SPECS:
            _data_parameter_detail(topic, values)
            return
        key = 'matrix_data_help_' + topic
        description = _t(key)
        if description == key:
            description = prompt or topic
        is_path = topic == 'status'
        current = values.get(topic) if values is not None else None
        lines = [
            _t('matrix_data_help_field_name').format(name=topic),
            _t('matrix_data_help_field_type').format(
                kind=_t('matrix_parameter_path_type') if is_path else _t('matrix_data_type_text')),
            _t('matrix_parameter_description').format(description=description),
            _t('matrix_parameter_current_value').format(
                value=json.dumps(display_path(current), ensure_ascii=False, default=str)),
        ]
        if is_path:
            lines.extend(('', _t('matrix_parameter_current_location').format(path=str(Path.cwd().resolve()))))
        _data_help_panel(_t('matrix_data_help_parameter_title').format(name=topic), '\n'.join(lines))
        return
    while True:
        print_heading(_t('matrix_data_help_title'))
        common = [
            'matrix_data_help_question_features', 'matrix_data_help_question_convert',
            'matrix_data_help_question_split', 'matrix_data_help_question_status',
            'matrix_help_commands', 'matrix_help_cli',
        ]
        print(_t('matrix_help_common_problems'))
        print_menu([(str(index), _t(key)) for index, key in enumerate(common, 1)])
        print('\n' + _t('matrix_help_parameter_section'))
        print_menu(' [7] ' + _t('matrix_help_browse_parameters'))
        print_menu(' [8] ' + _t('matrix_help_query_parameters'))
        print_menu(_t('matrix_prompt_nav'))
        choice = input(_t('matrix_data_help_select_prompt')).strip().lower()
        if choice == 'b':
            return
        if choice == '?':
            _data_help_panel(_t('matrix_data_help_title'), _t('matrix_data_help_navigation'))
        elif choice in {'1', '2', '3', '4', '5', '6'}:
            if choice == '6':
                from common.cli_help import browse
                browse('src/data.py', get_language())
                continue
            else:
                body = _t('matrix_data_help_topic_' + choice)
            _data_help_panel(_t('matrix_data_help_title'), body)
        elif choice == '7':
            _data_parameter_catalog()
        elif choice == '8':
            _data_parameter_query()
        else:
            print(_t('invalid_choice'))


def _print_data_prompt(prompt):
    """Indent menu options while retaining unindented questions and details."""
    options = []
    for line in prompt.splitlines():
        option = re.match(r'^\s*\[([^\]]+)\]\s*(.*)$', line)
        if option:
            options.append(option.groups())
        else:
            if options:
                print_menu(options)
                options = []
            print(line)
    if options:
        print_menu(options)


def _input_with_help(prompt, topic):
    print('\n--- ' + _t('data_step_title_' + topic) + ' ---')
    _print_data_prompt(prompt)
    print_menu(_t('matrix_prompt_nav'))
    while True:
        value = input('>> ').strip()
        if value == '?':
            _show_data_help(topic, prompt)
            continue
        return value

load_trans()


from . import dataset_process as dataProcess
from common.configuration import register_pickle_modules
register_pickle_modules(dataProcess)

# ==========================
# Dataset Features, Conversion, and File Utilities
# ==========================
def show_dataset_features(dataset):
    features = getattr(dataset, 'featureNames', [])
    if not features:
        print(_t('matrix_data_no_features'))
        return

    count = len(features)
    print(f"\n>>> {_t('feature_name')} ({_t('matrix_data_total_count').format(count=count)}):")

    
    sorted_features = sorted([str(f).strip() for f in features], key=str.lower)

    
    if count > 50:
        
        print_feature_grid(sorted_features[:25], is_simple=True)
        
        
        print(f"\n{_t('feature_ellipsis')}\n")
        
        
        print_feature_grid(sorted_features[-25:], is_simple=True)
    else:
        print_feature_grid(sorted_features)
    
    print("-" * 30)


def print_feature_grid(features_list, cols=5, is_simple=False):
    
    if "..." in features_list or is_simple:
        max_len = max(len(f) for f in features_list)
        col_width = max_len + 2
        for i in range(0, len(features_list), cols):
            row_items = features_list[i : i + cols]
            formatted_row = "".join([f"{item:<{col_width}}" for item in row_items])
            print(formatted_row)
    else:
        
        sorted_list = sorted([str(f).strip() for f in features_list], key=str.lower)
        groups = {}
        for item in sorted_list:
            char = item[0].upper()
            if char not in groups: groups[char] = []
            groups[char].append(item)

        max_len = max(len(f) for f in sorted_list)
        col_width = max_len + 1 

        for char in sorted(groups.keys()):
            group_items = groups[char]
            for i in range(0, len(group_items), cols):
                row_items = group_items[i : i + cols]
                formatted_row = " | ".join([f"{item:<{col_width}}" for item in row_items])
                print(formatted_row)


def feature_search_engine(dataset):
    dataset_features = getattr(dataset, 'featureNames', [])
    if not dataset_features:
        return

    feature_set = set(dataset_features)
    
    all_features_str = [str(f) for f in dataset_features]

    while True:
        choice = _input_with_help(_t("ask_search_features"), 'search').lower()
        if choice in {'n', 'b'}:
            break
        elif choice != 'y':
            continue
        
        raw_input = _input_with_help(_t("search_input_prompt"), 'search')
        if raw_input.lower() == 'b':
            break
        if not raw_input:
            continue

        clean_input = raw_input.strip("'\"")
        
        
        if os.path.isfile(clean_input) and clean_input.lower().endswith('.csv'):
            try:
                df_temp = pd.read_csv(clean_input, nrows=0)
                check_list = df_temp.columns.tolist()
                print(_t('matrix_data_loaded_columns').format(count=len(check_list)))
                
                missing_features = [f for f in check_list if f not in feature_set]
                print("-" * 30)
                if not missing_features:
                    print(_t("search_all_found").format(len(check_list)))
                else:
                    print(_t("search_missing_found").format(len(missing_features)))
                    print("-" * 15 + ' ' + _t('matrix_data_missing_columns_title') + ' ' + "-" * 15)
                    print_feature_grid(missing_features)
                print("-" * 30)

            except Exception as e:
                print(_t("err_search_file_read").format(format_exception(e)))
                continue
        
        
        else:
            search_term = clean_input
            
            matches = []
            for f in all_features_str:
                if f.lower().startswith(search_term.lower()):
                    
                    ratio = len(search_term) / len(f)
                    matches.append((f, ratio))
            
            print("-" * 30)
            if not matches:
                print(_t("search_no_match").format(search_term))
            else:
                
                matches.sort(key=lambda x: x[1], reverse=True)
                final_results = [m[0] for m in matches]
                
                print(_t("search_result_info").format(len(final_results)))
                print_feature_grid(final_results)
            print("-" * 30)


def convert_or_split(input_path, option, output_path, label_col, model_type, valScale,
                     shuffleIdx, exclude_file, colConflictChoice, rowConflictChoice,
                     translator, applyLog1p=False, inspect_features=True):
    from common.output_paths import resolve_output_directory
    paths = [Path(path).expanduser().resolve() for path in output_path]
    root = Path(os.path.commonpath([str(path.parent) for path in paths]))
    names = [path.relative_to(root).as_posix() for path in paths]
    destination = resolve_output_directory(root, names, stage='prepare')
    output_path = [destination / name for name in names]
    print(_t("msg_loading_data"))
    if option == '1':
        dataset = dataProcess.Dataset(
            fIn=input_path,
            modelType=model_type,
            labelColName=label_col,
            excludeFile=exclude_file,
            colConflictChoice=colConflictChoice,
            rowConflictChoice=rowConflictChoice,
            translator=translator,
            applyLog1p=applyLog1p,
        )
        if shuffleIdx and hasattr(dataset, 'removed_row_indices'):
            shuffleIdx = sync_shuffle_indices(shuffleIdx, dataset.removed_row_indices)
    elif option == '2':
        dataset = dataProcess.load_dataset(input_path)
    print(_t("load_success"))
    dataset.printLabelStat(_t('matrix_data_total_title'), translator=_t)
    # Feature inspection is optional and follows export.

    print(_t("msg_processing_data"))
    if shuffleIdx is not None:
        idx_list = shuffleIdx
        if len(idx_list) != len(dataset):
            print(_t("err_idx_mismatch"))
            print(_t("info_data_size").format(len(dataset)))
            print(_t("info_idx_size").format(len(idx_list)))
            sys.exit(1)

    from common.datasets.dataset_process import split_sample_indices, subset_samples, save_dataset
    indices = split_sample_indices(len(dataset), valScale, seed=None, order=shuffleIdx,
                                   names=[str(i) for i in range(len(output_path))])
    if shuffleIdx is not None and valScale:
        dataset.isUsedIdx = True
    for i, final_path in enumerate(output_path):
        part = subset_samples(dataset, indices[str(i)])
        part.printLabelStat(os.path.basename(final_path), translator=_t)
        save_dataset(part, final_path, input_format='BF')
        print(_t('save_success').format(path=final_path))
    dataset = subset_samples(dataset, indices['0'])

    if inspect_features:
        show_dataset_features(dataset)
        feature_search_engine(dataset)
        print("-" * 30)


def strip_pt_ext_for_cli_name(name):
    
    name = str(name).strip()
    base, ext = os.path.splitext(name)
    if ext.lower() == '.pt':
        return base
    return name


def normalize_output_names_for_cli(names_str):
    
    names = InSplit(names_str)
    return ','.join(strip_pt_ext_for_cli_name(n) for n in names if str(n).strip())

# ==========================
# Guided Input Engine
# ==========================
class Step:
    """One validated input step and its next transition in a guided workflow."""

    def __init__(self, key, prompt_fn, validate_fn, next_step):
        self.key = key
        self.prompt_fn = prompt_fn
        self.validate_fn = validate_fn
        self.next_step = next_step


class _DataBack(Exception):
    """Return from the current dataset operation to the main menu."""


class FlowEngine:
    """Run reversible guided steps while retaining validated answers."""

    def __init__(self, steps_dict, start_key):
        self.steps = steps_dict
        self.history = []
        self.current_key = start_key
        self.data = {}

    def start(self):
        while self.current_key:
            curr = self.steps[self.current_key]
            prompt_content = curr.prompt_fn(self.data) if callable(curr.prompt_fn) else curr.prompt_fn
            print('\n--- ' + _t('data_step_title_' + curr.key) + ' ---')
            if curr.key == 'valScale' and self.data.get('outputFileNum', 1) == 1:
                print(_t("msg_no_split_needed"))
                self.data['valScale']=None
                result = None
            else:
                _print_data_prompt(prompt_content)
                print_menu(_t('matrix_prompt_nav'))
                raw_in = input(_t('config_choice_select_2') if curr.key in {'option', 'naming_mode'} else '>> ').strip()
                if raw_in == '?':
                    _show_data_help(curr.key, prompt_content, self.data)
                    continue
                if raw_in.lower() == 'b':
                    if self.history:
                        self.current_key = self.history.pop()
                        continue
                    raise _DataBack
                try:
                    success, result = curr.validate_fn(raw_in, self.data)
                except _DataBack:
                    if self.history:
                        self.current_key = self.history.pop()
                        continue
                    raise
                if not success:
                    print(result)
                    continue
                self.data[curr.key] = result
                self.history.append(self.current_key)
            self.current_key = curr.next_step(result, self.data) if callable(curr.next_step) else curr.next_step
        return self.data



# ==========================
# Dataset Conversion and Split Configuration
# ==========================
def get_workflow():
    
    def val_option(val, d):
        val = val.strip()
        if val not in ('1', '2'): return False, _t("err_enter_1_2")
        return True, val

    
    def val_input_file(p, d):
        p = p.strip("'\"")
        if not os.path.exists(p): return False, _t("err_path_not_exist")
        ext = os.path.splitext(p)[1].lower()
        if d['option'] == '1' and ext != '.csv': return False, _t("err_need_csv")
        if d['option'] == '2' and ext != '.pt': return False, _t("err_need_pt")
        return True, p
    
    
    def val_exclude_file(p, d):
        p = p.strip("'\"")
        if not p: return True, None
        if not os.path.exists(p): return False, _t("err_path_not_exists")

        print(_t("msg_exclude_file_checking"))
        try:
            
            df_cols = pd.read_csv(d['inputFile'], nrows=0).columns.tolist()
            total_rows = len(pd.read_csv(d['inputFile'], usecols=[df_cols[0]]))

            
            ex_df = None
            for enc in ['utf-8', 'utf-8-sig', 'gb18030']:
                try:
                    ex_df = pd.read_csv(p, encoding=enc)
                    break
                except:
                    continue

            if ex_df is not None:
                all_errors = []  

                
                def check_rows_batch(col_name):
                    if col_name not in ex_df.columns: return set()
                    valid_indices = []
                    vals = ex_df[col_name].dropna()

                    for v in vals:
                        try:
                            num = float(v)
                            if not num.is_integer():
                                all_errors.append(_t("err_row_not_int").format(col_name, v))
                                continue
                            idx = int(num)
                            if idx < 0 or idx >= total_rows:
                                all_errors.append(_t("err_row_out_range").format(col_name, idx, total_rows - 1))
                                continue
                            valid_indices.append(idx)
                        except (ValueError, TypeError):
                            all_errors.append(_t("err_row_not_numeric").format(col_name, v))
                    return set(valid_indices)

                
                raw_ex_rows = check_rows_batch('exclude_rows')
                raw_in_rows = check_rows_batch('include_rows')

                
                if all_errors:
                    error_msg = _t("err_exclusion_summary") + "\n" + "\n".join(all_errors)
                    return False, error_msg

                
                def get_cols(col_name):
                    if col_name not in ex_df.columns: return set()
                    return set(ex_df[col_name].dropna().unique())

                raw_ex_cols, raw_in_cols = get_cols('exclude_columns'), get_cols('include_columns')

                actual = {
                    'ex_cols': {c for c in raw_ex_cols if c in df_cols},
                    'in_cols': {c for c in raw_in_cols if c in df_cols},
                    'ex_rows': raw_ex_rows,
                    'in_rows': raw_in_rows
                }

                
                col_conflicts = {c for c in raw_ex_cols if c in raw_in_cols if c in df_cols}
                if col_conflicts:
                    print(f"\n[!] {_t('err_conflict_cols').format(list(col_conflicts))}")
                    d['colConflictChoice'] = _input_with_help(_t('conflict_choice'), 'conflict').lower() or 'k'

                
                row_conflicts = raw_ex_rows & raw_in_rows
                if row_conflicts:
                    print(f"\n[!] {_t('err_conflict_rows').format(sorted(list(row_conflicts)))}")
                    d['rowConflictChoice'] = _input_with_help(_t('conflict_choice'), 'conflict').lower() or 'k'

        except Exception as e:
            return False, f"{_t('error_exclude_file')}: {format_exception(e)}"

        if d.get('colConflictChoice', None) is None and d.get('rowConflictChoice', None) is None:
            print(_t("msg_exclude_file_checked"))
        
        no_exit_cols = (raw_ex_cols | raw_in_cols) - (actual['ex_cols'] | actual['in_cols'])
        if no_exit_cols:
            print(f"[!] {_t('warn_no_exit_cols_menu').format(list(no_exit_cols))}")
        return True, p
    
    
    def val_output_file_num(val, d):
        val = val.strip()
        if not val:
            return True, 3
        try: val = int(val)
        except: return False, _t("err_enter_num")
        if val < 1: return False, _t("err_num_gt_0")
        if val == 1 and d['option'] == '2': return False, _t("err_split_min_2")
        return True, val

    
    def val_model_type(val, d):
        val = val.strip().lower()
        if not val: return True, 'cls'
        if val in ('cls', 'reg'): return True, val
        return False, _t("err_enter_cls_reg")

    
    def val_label_name(val, d):
        return True, val.strip() if val.strip() else 'target'

    
    def val_val_scale(val, d):
        val = val.strip()
        if val:
            try:
                v = InSplit(val, convert_to_float=True)
                if len(v) > d['outputFileNum'] - 1: return False, _t("err_ratio_exceed")
                for i in v:
                    if i < 0: return False, _t("err_ratio_negative")
                return True, val
            except Exception as err: return False, _t("err_scale_invalid").format(format_exception(err))
        return True, ','.join(['0.15'] * (d['outputFileNum'] - 1))

    
    def val_output_dir(val, d):
        val = val.strip("'\"")
        if val == "":
            val = get_default_output_dir()
        if not os.path.exists(val):
            try: os.makedirs(val)
            except: return False, _t("err_mkdir_fail")
        return True, val

    
    def val_naming_mode(val, d):
        val = val.strip()
        if not val: return True, '1'
        if val in ('1', '2', '3'): return True, val
        return False, _t("err_enter_1_2_3")

    
    def val_output_file_name(val, d):
        num, mode = d['outputFileNum'], d['naming_mode']
        base = os.path.splitext(os.path.basename(d['inputFile']))[0]
        print(_t("manual_input_start").format(num=num))
        names = []
        for i in range(num):
            while True:
                prompt = _t("manual_input_idx").format(idx=i+1) + _t("label_name" if mode == '2' else "label_suffix") + _t("no_path_ext")
                n = _input_with_help(prompt, 'outputFileName')
                if n.lower() == 'b':
                    raise _DataBack
                if not n: continue
                if os.path.basename(n) != n: print(_t("warn_no_path")); continue
                _, ext = os.path.splitext(n)
                if ext: print(_t("warn_no_ext")); continue
                final_n = n + ".pt" if mode == '2' else f"{base}_{n}.pt"
                if final_n in names: print(_t("warn_duplicate")); continue
                names.append(final_n); break
        return True, ",".join(names)

    
    def val_shuffle_idx(val, d):
        val = val.strip("'\"")
        if not val: return True, None

        if not os.path.exists(val):
            return False, _t("err_invalid_csv_path")

        try:
            load_index_file(val)
            return True, val
        except Exception as e:
            return False, _t("err_csv_verify_fail") + format_exception(e)


    def val_seed(val, d):
        val = val.strip()
        if not val:
            return True, 42
        try:
            return True, int(val)
        except ValueError:
            return False, _t("matrix_data_seed_integer_error")

    
    def show_CLI(d):
        normalize_paths(d)
        str_cmd = "python src/data.py --lang " + get_language()
        str_cmd += " -op " + d['option'] if d['option'] != '1' else ""
        str_cmd += " -i " + "\"" + d['inputFile'] + "\""
        str_cmd += " -ex " + "\"" + d['excludeFile'] + "\"" if d['excludeFile'] is not None else ""
        str_cmd += " -col " + d['colConflictChoice'] if d.get('colConflictChoice', None) is not None else ""
        str_cmd += " -row " + d['rowConflictChoice'] if d.get('rowConflictChoice', None) is not None else ""
        str_cmd += " -num " + f"{d['outputFileNum']}" if d['outputFileNum'] > 1 else ""
        str_cmd += " -t " + d['modelType'] if d['modelType'] != 'cls' else ""
        str_cmd += " -l " + d['labelName'] if d['labelName'] != 'target' else ""
        str_cmd += " -v " + d['valScale'] if d['valScale'] else ""
        str_cmd += " -od " + "\"" + d['outputDir'] + "\"" if os.path.abspath(d['outputDir']) != os.path.abspath(get_default_output_dir()) else ""
        str_cmd += " -o " + normalize_output_names_for_cli(d['outputFileName']) if d.get('outputFileName', 'Auto') != 'Auto' else ""
        str_cmd += " -s " + "\"" + d['shuffleIdx'] + "\"" if d['shuffleIdx'] else ""
        str_cmd += " --seed " + str(d['seed']) if d.get('seed') is not None else ""
        str_cmd += " -log" if d.get('applyLog1p', False) else ""
        return str_cmd + " --yes"

    
    def confirm_prompt(d):
        summary = "\n" + "═" * 45 + "\n"
        summary += _t("preview_title") + "\n"
        summary += "═" * 45 + "\n"
        summary += _t("preview_op") + str(d['option']) + "\n"
        summary += _t("preview_input") + str(d['inputFile']) + "\n"
        summary += _t("preview_filter_file") + str(d['excludeFile']) + "\n"
        summary += _t("preview_log1p") + str(d.get('applyLog1p', False)) + "\n"
        summary += _t("preview_col_conflict") + str(d.get('colConflictChoice', None)) + "\n"
        summary += _t("preview_row_conflict") + str(d.get('rowConflictChoice', None)) + "\n"
        summary += _t("preview_out_num") + str(d['outputFileNum']) + "\n"
        summary += _t("preview_model") + str(d['modelType']) + "\n"
        summary += _t("preview_label") + str(d['labelName']) + "\n"
        summary += _t("preview_ratio") + str(d['valScale']) + "\n"
        summary += _t("preview_dir") + str(d['outputDir']) + "\n"
        summary += _t("preview_names") + str(d.get('outputFileName', 'Auto')) + "\n"
        summary += _t("preview_idx") + str(d['shuffleIdx']) + "\n"
        summary += _t("matrix_data_preview_seed") + str(d.get('seed')) + "\n"
        summary += "═" * 45 + "\n"
        summary += _t("cmd_header") + "\n"
        summary += show_CLI(d) + "\n"
        summary += "─" * 45 + "\n"
        summary += _t("confirm_start")
        return summary

    
    return {
        "option":         Step("option",         _t("step_1_op"),            val_option,            "inputFile"),
        "inputFile":      Step("inputFile",      _t("step_2_input"),         val_input_file,         "excludeFile"),
        'excludeFile':    Step('excludeFile',    _t("filter_config_prompt"),  val_exclude_file,        "applyLog1p"),
        "applyLog1p":     Step("applyLog1p",     _t("step_log1p_prompt"),     lambda v, d: (True, v.lower() == 'y'), "outputFileNum"),
        "outputFileNum":  Step("outputFileNum",  _t("step_3_num"),            val_output_file_num,    "modelType"),
        "modelType":      Step("modelType",      _t("step_4_model"),          val_model_type,         "labelName"),
        "labelName":      Step("labelName",      _t("step_5_label"),          val_label_name,         "valScale"),
        "valScale":       Step("valScale",       lambda d: _t("step_6_scale").format(n=d.get('outputFileNum', 2)-1), val_val_scale, "outputDir"),
        "outputDir":      Step("outputDir",      _t("step_7_dir"),            val_output_dir,         "naming_mode"),
        "naming_mode":    Step("naming_mode",    _t("step_8_naming"),         val_naming_mode,        lambda v,d: 'shuffleIdx' if d['naming_mode'] == '1' else 'outputFileName'),
        "outputFileName": Step("outputFileName", _t("manual_name_confirm"),   val_output_file_name,   "shuffleIdx"),
        "shuffleIdx":     Step("shuffleIdx",     _t("step_9_idx_file_prompt"),val_shuffle_idx,        "seed"),
        "seed":           Step("seed",           _t("matrix_data_seed_prompt"), val_seed,              "confirm"),
        "confirm":        Step("confirm",        confirm_prompt,              lambda v,d: (True, v),  None)
    }


def validate_args_in_cli(args_dict):
    for key in ('valScale', 'outputFileName'):
        if isinstance(args_dict.get(key), (list, tuple)):
            args_dict[key] = ','.join(map(str, args_dict[key]))
    errors = []

    # 1. option
    opt = args_dict['option']
    if opt not in ('1', '2'):
        errors.append(_t("err_cli_option"))

    
    inp = args_dict['inputFile']
    if not os.path.exists(inp):
        errors.append(_t("err_file_not_exists_fmt").format(inp))
    else:
        ext = os.path.splitext(inp)[1].lower()
        if opt == '1' and ext != '.csv':
            errors.append(_t("err_cli_csv_mode"))
        if opt == '2' and ext != '.pt':
            errors.append(_t("err_cli_pt_mode"))

    
    ex = args_dict.get('excludeFile')
    if ex is not None and not os.path.exists(ex):
        errors.append(_t("err_cli_exclude_not_exists").format(ex))

    # 4. outputFileNum
    num = args_dict['outputFileNum']
    if num < 1:
        errors.append(_t("err_cli_num_pos"))
    if opt == '2' and num < 2:
        errors.append(_t("err_cli_num_split"))

    # 5. modelType
    mt = args_dict['modelType'].lower()
    if mt not in ('cls', 'reg'):
        errors.append(_t("err_cli_model_type"))
    args_dict['modelType'] = mt  

    # 6. labelName
    ln = args_dict.get('labelName')
    if ln is not None and ln == '':
        errors.append(_t("err_cli_label_empty"))

    # 7. valScale
    vs = args_dict.get('valScale')
    if vs is not None:
        try:
            val_scale_list = InSplit(vs, convert_to_float=True)
            if len(val_scale_list) > num - 1:
                errors.append(_t("err_cli_scale_count"))
            for v in val_scale_list:
                if v < 0:
                    errors.append(_t("err_cli_scale_neg"))
        except Exception as e:
            errors.append(_t("err_cli_scale_fmt").format(format_exception(e)))

    # 8. shuffleIdx
    si = args_dict.get('shuffleIdx')
    if si is not None:
        if not os.path.exists(si):
            errors.append(_t("err_cli_idx_not_exists").format(si))
        else:
            try:
                
                load_index_file(si)
            except Exception as e:
                errors.append(_t("err_cli_idx_fail").format(format_exception(e)))

    # 9. outputFileName
    ofn = args_dict.get('outputFileName')
    if ofn is not None:
        names = InSplit(ofn)
        if len(names) != num:
            errors.append(_t("err_cli_name_mismatch").format(len(names), num))
        normalized_names = []
        for n in names:
            n = n.strip()
            if os.path.basename(n) != n:
                errors.append(_t("err_cli_name_path").format(n))
                continue
            base, ext = os.path.splitext(n)
            
            if ext and ext.lower() != '.pt':
                errors.append(_t("err_cli_name_ext").format(n))
                continue
            normalized_names.append(base if ext.lower() == '.pt' else n)

        
        if not errors and normalized_names:
            args_dict['outputFileName'] = ','.join(normalized_names)

    
    if errors:
        print("\n".join(errors), file=sys.stderr)
        sys.exit(1)

# ==========================
# Standalone Command-Line and Interactive Entry
# ==========================
def _interactive_dataset_task():
    engine = FlowEngine(get_workflow(), 'option')
    data = engine.start()
    if str(data.get('confirm', '')).strip().lower() not in ('', 'y', 'yes', '1'):
        return
    execute_from_engine(data)
    print(_t('task_success'))


def _interactive_dataset_inspection():
    """Expose dataset inspection through the public data menu."""
    path = _input_with_help(_t('view_path_prompt'), 'status').strip("'\"")
    if path.lower() == 'b':
        return
    if not os.path.exists(path):
        print(_t('err_file_not_exists'))
        return
    if not path.endswith('.pt'):
        print(_t('err_invalid_format'))
        return
    inspect_dataset_file(path)


def inspect_dataset_file(path):
    """Inspect either a historical Dataset pickle or a canonical tensor PT."""
    from types import SimpleNamespace
    from common.data_evaluation import DataPipeline
    from common.datasets.dataset_process import read_source
    from common.training.settings import ConfigManager

    dataset = read_source(Path(path))
    if hasattr(dataset, 'printLabelStat'):
        dataset.printLabelStat(path, translator=_t)
        show_dataset_features(dataset)
        feature_search_engine(dataset)
        return
    config = ConfigManager(PROJECT_ROOT).initial()
    pipeline = DataPipeline(config)
    report = pipeline.inspect(Path(path), payload=dataset)
    print(_t('data_inspection_summary').format(count=report['sample_count'],
             format=report['input_spec']['input_format'], shapes=report['sampled_shapes']))
    if 'label_counts' in report:
        print(_t('data_inspection_label_counts').format(counts=report['label_counts']))
    if 'label_positive_counts' in report:
        print(_t('data_inspection_label_counts').format(counts=report['label_positive_counts']))
    metadata = dataset.get('metadata', {}) if isinstance(dataset, dict) else {}
    features = (dataset.get('feature_names', metadata.get('feature_names', []))
                if isinstance(dataset, dict) else [])
    view = SimpleNamespace(featureNames=features)
    show_dataset_features(view)
    feature_search_engine(view)


def execute_from_engine(data):
    from common.datasets.dataset_process import processing_defaults
    data = processing_defaults(normalize_paths(data))
    for key in ('valScale', 'outputFileName'):
        if isinstance(data.get(key), (list, tuple)):
            data[key] = ','.join(map(str, data[key]))
    seed = data.get('seed')
    if seed not in (None, '', 'None'):
        np.random.seed(int(seed))


    class Args:
        """Validated command-line attributes for the processing workflow."""
        pass

    args = Args()
    args.option            = data['option']
    args.inputFile         = data['inputFile']
    args.excludeFile       = data['excludeFile']
    args.colConflictChoice = data.get('colConflictChoice', None)
    args.rowConflictChoice = data.get('rowConflictChoice', None)
    args.outputFileNum     = data['outputFileNum']
    args.modelType         = data['modelType']
    args.label             = data['labelName']
    args.valScale          = data['valScale']
    args.outputDir         = data['outputDir']
    args.outputFileName    = data.get('outputFileName',None)
    args.shuffleIdx        = data.get('shuffleIdx',None)
    args.applyLog1p        = data.get('applyLog1p', False) 

    base, _ = os.path.splitext(os.path.basename(args.inputFile))
    if not args.outputFileName and args.outputFileNum == 3:
        args.outputFileName = 'train,val,test'
    if not args.valScale and args.outputFileNum > 1:
        args.valScale = ','.join(['0.15'] * (args.outputFileNum - 1))
    output_file_name = InSplit(args.outputFileName) if args.outputFileName else []
    valScale = InSplit(args.valScale, True) if args.valScale else []
    shuffleIdx = None
    if args.shuffleIdx:
        loaded_list = load_index_file(args.shuffleIdx)
        shuffleIdx = loaded_list

    output = addOutputPath(output_file_name, args.outputFileNum, base, args.outputDir)
    while len(valScale) < args.outputFileNum - 1: valScale.append(None)

    dataset = convert_or_split(
        args.inputFile, args.option, output, args.label, args.modelType,
        valScale, shuffleIdx, args.excludeFile, args.colConflictChoice,
        args.rowConflictChoice, translator=_t, applyLog1p=args.applyLog1p,
        inspect_features=bool(data.get('inspectFeatures', True)),
    )
    if dataset:
        show_dataset_features(dataset)


from common.cli_help import in_project_directory, relative_path, normalize_paths, display_path


@in_project_directory
def main():
    
    load_trans()

    
    def get_dynamic_parser():
        
        from common.cli_help import ArgumentParser
        parser = ArgumentParser(
            description=_t("script_desc"), 
            add_help=False
        )

        parser.add_argument('-op', '--option', help=_t("op_type_desc"), default='1')
        parser.add_argument('-i', '--inputFile', help=_t("input_path_desc"))
    
        
        parser.add_argument('-ex', '--excludeFile', help=_t("filter_path_desc"))
        parser.add_argument('-col', '--colConflictChoice', choices=['k', 'r'],help=_t("col_conflict_choice_desc"))
        parser.add_argument('-row', '--rowConflictChoice', choices=['k', 'r'], help=_t("row_conflict_choice_desc"))
        parser.add_argument('-log', '--applyLog1p', action='store_true', help=_t("log1p_desc")) 
    
        
        parser.add_argument('-num', '--outputFileNum', type=int, help=_t("output_num_desc"), default=3)
        parser.add_argument('-t', '--modelType', help=_t("model_type_desc"), default='cls')
        parser.add_argument('-l', '--labelName', help=_t("label_col_desc"), default='target')
        parser.add_argument('-v', '--valScale', help=_t("split_basis_desc"))
    
        
        parser.add_argument('-od', '--outputDir', help=_t("output_dir_desc"), default=get_default_output_dir())
        parser.add_argument('-o', '--outputFileName', help=_t("output_name_desc"))
    
        
        parser.add_argument('-s', '--shuffleIdx', help=_t("idx_file_desc"))
        parser.add_argument('--seed', type=int, default=42,
                            help=_t('matrix_data_seed_argument'))
        parser.add_argument('--no-apply-log1p', dest='applyLog1p', action='store_false',
                            help=_t('log1p_desc'))
        parser.add_argument('--inspect-features', dest='inspectFeatures', action='store_true')
        parser.add_argument('--no-inspect-features', dest='inspectFeatures',
                            action='store_false', default=True,
                            help=_t('matrix_data_help_inspect_features'))
        parser.add_argument('--lang', choices=['en', 'cn'], default=get_language(), help=_t('lang_desc'))
    
        
        parser.add_argument('-h', '--help', '-help', action='help', help=_t("help_desc"))
    
        parser.add_argument('--help-topic', nargs='?', const='cli', choices=('cli',), help=_t('matrix_help_cli'))
        return parser

    
    from common.cli_help import ArgumentParser
    language_parser = ArgumentParser(add_help=False)
    language_parser.add_argument('--lang', choices=['en', 'cn'], default=get_language())
    language_args, remaining_args = language_parser.parse_known_args()
    set_ui_language(language_args.lang)
    if remaining_args:
        parser = get_dynamic_parser()
        args = parser.parse_args()
        from common.datasets.dataset_process import processing_defaults
        args_dict = processing_defaults(normalize_paths(vars(args)))
        validate_args_in_cli(args_dict)
        try:
            execute_from_engine(args_dict)
        except KeyboardInterrupt:
            print()
            return
    
    else:
        while True:
            print_heading(_t('tool_title'))
            print_menu([
                _t('matrix_data_menu_interactive'), _t('matrix_data_menu_stats'),
                _t('matrix_data_menu_help'), _t('menu_lang'), _t('menu_quit'),
            ])

            try:
                choice = input(_t("choice_prompt")).strip().lower()
            except KeyboardInterrupt:
                print()
                continue
            if choice == '3':
                try:
                    _show_data_help()
                except KeyboardInterrupt:
                    print()
                    continue
            elif choice == '1':
                try:
                    _interactive_dataset_task()
                except (_DataBack, KeyboardInterrupt):
                    print()
                    continue
            elif choice == '2':
                path = _input_with_help(_t("view_path_prompt"), 'status').strip("'\"")
                if path.lower() == 'b':
                    continue
                if not os.path.exists(path): print(_t("err_file_not_exists")); continue
                if not path.endswith('.pt'): print(_t("err_invalid_format")); continue
                inspect_dataset_file(path)
            elif choice == 'l':
                set_ui_language('cn' if get_language() == 'en' else 'en')
                from common.cli_help import set_language as set_help_language
                set_help_language(get_language())
                print(_t('msg_lang_switched').format(get_language().upper()))
            elif choice == 'q': 
                print(_t("msg_exit"))
                break


def _guided_output_directory(value, default):
    """Validate an output path without creating directories before confirmation."""
    value = str(value or default).strip().strip('"\'')
    candidate = Path(value).expanduser()
    if candidate.exists() and not candidate.is_dir():
        raise ValueError(_t('guided_output_directory_file', path=value))
    parent = candidate
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    if not parent.is_dir():
        raise ValueError(_t('guided_output_directory_file', path=str(parent)))
    return value


def _tensor_file_info(source, member=None):
    """Inspect local field names and shapes without retaining feature arrays."""
    from common.datasets.dataset_process import read_source, read_table, LocalArchive
    source = Path(source).expanduser()
    if member:
        with LocalArchive(source) as archive:
            return _tensor_payload_info(read_source(archive / member))
    suffix = source.suffix.lower()
    if suffix in {'.csv', '.tsv'} or source.name.lower().endswith(('.csv.gz', '.tsv.gz')):
        frame = read_table(source, nrows=1)
        if frame.empty:
            raise ValueError(_t('guided_source_empty'))
        return {'kind': 'table', 'fields': set(frame.columns), 'shapes': {}, 'rows': None}
    if suffix == '.parquet':
        import pyarrow.parquet as pq
        schema = pq.ParquetFile(source)
        return {'kind': 'table', 'fields': set(schema.schema_arrow.names), 'shapes': {},
                'rows': schema.metadata.num_rows}
    if suffix == '.npy':
        data = np.load(source, mmap_mode='r', allow_pickle=False)
        return {'kind': 'array', 'fields': set(), 'shape': tuple(data.shape)}
    if suffix == '.npz':
        import zipfile
        shapes = {}
        with np.load(source, allow_pickle=False) as data, zipfile.ZipFile(source) as archive:
            fields = set(data.files)
            for name in fields:
                with archive.open(name + '.npy') as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, _ = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, _ = np.lib.format.read_array_header_2_0(stream)
                    else:
                        shape = data[name].shape
                    shapes[name] = tuple(shape)
        return {'kind': 'record', 'fields': fields, 'shapes': shapes}
    if suffix in {'.h5', '.hdf5', '.mat'}:
        import h5py
        try:
            with h5py.File(source, 'r') as handle:
                shapes = {}
                def visit(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        shape = tuple(obj.shape)
                        if suffix == '.mat' and 'MATLAB_class' in obj.attrs:
                            shape = tuple(reversed(shape))
                        shapes[name] = shape
                handle.visititems(visit)
                return {'kind': 'record', 'fields': set(shapes), 'shapes': shapes}
        except OSError:
            if suffix != '.mat':
                raise
        from scipy.io import whosmat
        shapes = {name: tuple(shape) for name, shape, _ in whosmat(source)}
        return {'kind': 'record', 'fields': set(shapes), 'shapes': shapes}
    return _tensor_payload_info(read_source(source))


def _tensor_payload_info(payload):
    """Describe supported payload containers using the processing reader's aliases."""
    def shape_of(value):
        if hasattr(value, 'shape'):
            return tuple(value.shape)
        try:
            return tuple(np.asarray(value).shape)
        except ValueError:
            shapes = [tuple(np.asarray(item).shape) for item in value]
            if shapes and all(len(shape) == 2 and shape[-1] == shapes[0][-1] for shape in shapes):
                return (len(value), None, shapes[0][-1])
            raise
    if isinstance(payload, pd.DataFrame):
        return {'kind': 'table', 'fields': set(payload.columns), 'shapes': {}, 'rows': len(payload)}
    if isinstance(payload, dict):
        shapes = {name: shape_of(value)
                  for name, value in payload.items()
                  if name != 'metadata' and (isinstance(value, (np.ndarray, list, tuple)) or hasattr(value, 'shape'))}
        return {'kind': 'record', 'fields': set(payload), 'shapes': shapes,
                'single_record': 'sampling_rate' in payload.get('metadata', {})}
    if hasattr(payload, 'x') and hasattr(payload, 'y'):
        return {'kind': 'record', 'fields': {'x', 'y'},
                'shapes': {'x': tuple(payload.x.shape), 'y': tuple(payload.y.shape)}}
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        fields = set.intersection(*(set(row) for row in payload))
        return {'kind': 'record', 'fields': fields, 'shapes': {}, 'rows': len(payload), 'exact_fields': True}
    if isinstance(payload, (list, tuple)) and len(payload) == 2:
        return {'kind': 'record', 'fields': {'x', 'y'},
                'shapes': {'x': np.asarray(payload[0]).shape, 'y': np.asarray(payload[1]).shape}}
    return {'kind': 'array', 'fields': set(), 'shape': tuple(np.asarray(payload).shape)}


def _tensor_field_shape(info, name, aliases=()):
    if info['kind'] == 'array':
        return info.get('shape')
    if info['kind'] != 'record':
        return None
    for key in (name, *(aliases if not info.get('exact_fields') else ())):
        if key in info['fields']:
            return info.get('shapes', {}).get(key)
    raise ValueError(_t('guided_source_field_missing', field=name,
                        fields=', '.join(sorted(map(str, info['fields'])))))



def _interactive_tensor_task():
    """Validate reversible preparation steps before calling the shared processor."""
    from common.datasets.dataset_process import run_processing, IMAGE_SUFFIXES, source_member
    from common.datasets.dataset_process import LocalArchive, validate_relative_name, read_table
    supported = {'.csv', '.tsv', '.parquet', '.npy', '.npz', '.pt', '.pth', '.pkl', '.pickle',
                 '.json', '.jsonl', '.h5', '.hdf5', '.mat', '.hea', '.dat'}
    cache = {}

    def info(data, label=False):
        path = Path(data['labelFile'] if label else data['inputFile']).expanduser()
        member = None if label else data.get('archiveMember')
        key = (str(path.resolve()), path.stat().st_mtime_ns, member)
        if key not in cache:
            cache[key] = _tensor_file_info(path, member)
        return cache[key]

    def clean(value):
        return value.strip().strip('"\'')

    def choice(options, default):
        def validate(value, data):
            value = value or default
            if value not in options:
                raise ValueError(_t('data_tensor_choice', values=', '.join(options)))
            return value
        return validate

    def source_kind(value, data):
        value = choice(['array', 'images', 'sequences'], 'array')(value, data)
        expected = {'images': 'BCHW', 'sequences': 'BLD'}.get(value)
        if expected and data['inputFormat'] != expected:
            raise ValueError(_t('guided_source_format', source=value, format=expected))
        return value

    def input_path(value, data):
        value = clean(value)
        if not value:
            raise ValueError(_t('guided_required_input'))
        path = Path(value).expanduser()
        if data['sourceType'] in {'images', 'sequences'}:
            if not path.is_dir():
                raise ValueError(_t('guided_directory_required', path=value))
        elif not path.is_file():
            raise ValueError(_t('err_file_not_exists_fmt').format(value))
        elif path.suffix.lower() not in supported | {'.zip', '.gz'}:
            raise ValueError(_t('guided_source_extension', path=value))
        elif path.suffix.lower() == '.gz' and not path.name.lower().endswith(('.csv.gz', '.tsv.gz')):
            raise ValueError(_t('guided_source_extension', path=value))
        return value

    def label_path(value, data):
        value = clean(value)
        if value:
            path = Path(value).expanduser()
            if not path.is_file():
                raise ValueError(_t('err_file_not_exists_fmt').format(value))
            if data['sourceType'] in {'images', 'sequences'}:
                if path.suffix.lower() not in {'.csv', '.tsv', '.parquet'} and not path.name.lower().endswith(('.csv.gz', '.tsv.gz')):
                    raise ValueError(_t('guided_label_table_required'))
            else:
                info({**data, 'labelFile': value}, label=True)
            return value
        if data['sourceType'] == 'sequences':
            raise ValueError(_t('guided_label_table_required'))
        if data['sourceType'] == 'images':
            if not any(p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                       for p in Path(data['inputFile']).expanduser().glob('*/*')):
                raise ValueError(_t('guided_image_labels_required'))
        elif Path(data['inputFile']).suffix.lower() != '.zip' and info(data)['kind'] == 'array':
            raise ValueError(_t('data_tensor_labels_required'))
        return None

    def archive_member(value, data):
        value = clean(value)
        if not value:
            raise ValueError(_t('guided_required_input'))
        validate_relative_name(value)
        with LocalArchive(data['inputFile']) as archive:
            if not (archive / value).is_file():
                raise ValueError(_t('err_file_not_exists_fmt').format(value))
        info({**data, 'archiveMember': value})
        return value

    def feature_field(value, data):
        value = value or 'x'
        if data['sourceType'] == 'array':
            _tensor_field_shape(info(data), value, ('X', 'features', 'data') if value == 'x' else ())
        return value

    def label_field(value, data):
        value = value or 'y'
        if data['sourceType'] == 'array':
            labels = info(data, label=True) if data.get('labelFile') else info(data)
            if labels['kind'] == 'array' and not data.get('labelFile'):
                raise ValueError(_t('data_tensor_labels_required'))
            _tensor_field_shape(labels, value, ('Y', 'labels', 'target') if value == 'y' else ())
        return value

    def label_name(value, data):
        value = value or 'target'
        labels = info(data, label=True) if data.get('labelFile') else (info(data) if data['sourceType'] == 'array' else None)
        if labels and labels['kind'] == 'table' and value not in labels['fields']:
            raise ValueError(_t('guided_source_field_missing', field=value, fields=', '.join(map(str, sorted(labels['fields'])))))
        return value

    def file_column(value, data):
        value = value or 'file'
        if data['sourceType'] in {'images', 'sequences'} and data.get('labelFile'):
            table = read_table(data['labelFile'])
            if value not in table:
                raise ValueError(_t('data_tensor_manifest_columns'))
            names = table[value]
            if table.empty or names.isna().any() or names.astype(str).duplicated().any():
                raise ValueError(_t('data_tensor_duplicate_ids'))
            for name in names.astype(str):
                path = source_member(Path(data['inputFile']).expanduser(), name)
                if not path.is_file():
                    raise ValueError(_t('err_file_not_exists_fmt').format(name))
                if data['sourceType'] == 'images' and path.suffix.lower() not in IMAGE_SUFFIXES:
                    raise ValueError(_t('guided_source_extension', path=name))
        return value

    def layout(value, data):
        value = choice({'BF': ['BF'], 'BLD': ['BLD', 'BDL'], 'BCHW': ['BCHW', 'BHWC', 'BHW']}[data['inputFormat']], data['inputFormat'])(value, data)
        if data['sourceType'] == 'array':
            shape = _tensor_field_shape(info(data), data['featureField'], ('X', 'features', 'data') if data['featureField'] == 'x' else ())
            if shape:
                actual_rank = len(shape) + int(bool(info(data).get('single_record') and len(shape) == 2))
                if actual_rank != {'BF': 2, 'BLD': 3, 'BDL': 3, 'BCHW': 4, 'BHWC': 4, 'BHW': 3}[value]:
                    raise ValueError(_t('data_tensor_rank', format=value))
        return value

    def integer(value, data):
        number = int(value or '3')
        if number < 1:
            raise ValueError(_t('data_tensor_output_count'))
        return number

    def scales(value, data):
        values = InSplit(value or ','.join(['0.15'] * (data['outputFileNum'] - 1)), True)
        if len(values) != data['outputFileNum'] - 1 or any(not np.isfinite(v) or v < 0 or (v >= 1 and int(v) != v) for v in values):
            raise ValueError(_t('data_tensor_invalid_scale'))
        return values

    def seed(value, data):
        number = int(value or '42')
        if not 0 <= number < 2 ** 32:
            raise ValueError(_t('guided_seed_range'))
        return number

    def image_size(value, data):
        values = [int(v) for v in value.split(',')] if value else None
        if values is not None and (len(values) != 2 or min(values) < 1):
            raise ValueError(_t('data_tensor_prompt_imageSize'))
        return values

    def boolean(value, data):
        value = value.lower()
        if value not in ('', 'y', 'yes', 'true', '1', 'n', 'no', 'false', '0'):
            raise ValueError(_t('err_invalid_yn'))
        return value in ('y', 'yes', 'true', '1')

    def confirm(value, data):
        if value.lower() not in ('', 'y', 'yes', '1', 'n', 'no', '0'):
            raise ValueError(_t('err_invalid_yn'))
        if value.lower() in ('', 'y', 'yes', '1') and data['sourceType'] == 'array':
            source = info(data)
            shape = _tensor_field_shape(source, data['featureField'], ('X', 'features', 'data') if data['featureField'] == 'x' else ())
            if shape:
                count = 1 if source.get('single_record') else shape[0]
                labels = info(data, label=True) if data.get('labelFile') else source
                yshape = _tensor_field_shape(labels, data['labelField'], ('Y', 'labels', 'target') if data['labelField'] == 'y' else ())
                if yshape and (not yshape or yshape[0] != count):
                    raise ValueError(_t('data_tensor_count_mismatch'))
                remaining = count
                for scale in data.get('valScale') or []:
                    taken = max(1, int(remaining * scale)) if scale < 1 else int(scale)
                    if not 0 < taken < remaining:
                        raise ValueError(_t('data_tensor_invalid_scale'))
                    remaining -= taken
        return value

    def validated(validator):
        def validate(value, data):
            try:
                return True, validator(value, data)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                return False, _t('guided_invalid_value', error=str(exc))
        return validate

    naming = get_workflow()
    fields = [
        ('inputFormat', choice(['BF', 'BLD', 'BCHW'], 'BLD')),
        ('sourceType', source_kind), ('inputFile', input_path), ('labelFile', label_path),
        ('archiveMember', archive_member), ('featureField', feature_field), ('labelField', label_field),
        ('labelName', label_name), ('fileColumn', file_column), ('inputLayout', layout),
        ('imageMode', choice(['RGB', 'L'], 'RGB')), ('imageSize', image_size),
        ('imageScale', choice(['none', 'unit'], 'none')), ('applyLog1p', boolean),
        ('outputFileNum', integer), ('valScale', scales),
        ('outputDir', lambda value, data: _guided_output_directory(value, 'runs/data')),
        ('naming_mode', None), ('outputFileName', None), ('seed', seed), ('confirm', confirm),
    ]
    steps = {}
    for i, (key, validator) in enumerate(fields):
        next_key = fields[i + 1][0] if i + 1 < len(fields) else None
        def advance(value, data, next_key=next_key):
            target = next_key
            if target == 'archiveMember' and Path(data.get('inputFile', '')).suffix.lower() != '.zip':
                target = 'featureField'
            if target == 'outputFileName' and data.get('naming_mode') == '1':
                target = 'seed'
            while target in ('imageMode', 'imageSize', 'imageScale') and data.get('sourceType') != 'images':
                target = fields[[name for name, _ in fields].index(target) + 1][0]
            return target
        prompt = naming[key].prompt_fn if key in {'naming_mode', 'outputFileName'} else _t('data_tensor_prompt_' + key)
        callback = naming[key].validate_fn if validator is None else validated(validator)
        steps[key] = Step(key, prompt, callback, advance)
    data = FlowEngine(steps, 'inputFormat').start()
    if str(data.pop('confirm', '')).lower() not in ('', 'y', 'yes', '1'):
        return
    run_processing(data)

from common.datasets.dataset_process import get_default_output_dir, load_index_file, addOutputPath, InSplit
