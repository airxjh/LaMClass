#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Shared terminal presentation and project messages.

Responsibilities
----------------
- Render bilingual project prompts and parameter help.
- Normalize displayed paths while preserving external diagnostic text.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
import unicodedata
import warnings
from contextlib import contextmanager
from functools import wraps
from pathlib import Path



# ==========================
# Project-relative paths
# ==========================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CATALOGS = {}


def load_catalog(path=None):
    """Read the shared bilingual catalog once for all workflow modules."""
    source = Path(path) if path is not None else Path(__file__).with_name('translations.json')
    source = source.resolve()
    if source not in _CATALOGS:
        catalog = json.loads(source.read_text(encoding='utf-8-sig'))
        if not isinstance(catalog, dict) or any(not isinstance(entry, dict) or
                not all(isinstance(entry.get(lang), str) for lang in ('en', 'cn'))
                for entry in catalog.values()):
            raise ValueError('translations.json must contain complete en/cn messages')
        _CATALOGS[source] = catalog
    return _CATALOGS[source]


PATH_KEYS = {
    'project_root', 'model_file', 'output_dir', 'source_config', 'source_config_path',
    'train_path', 'validation_path', 'test_path', 'train_source', 'path', 'file', 'source_file',
    'trainFile', 'valFile', 'testFile', 'outputDir', 'discreteFile', 'customKernelFile',
    'processCheckpointDir', 'visTemplate', 'saveVisConfig', 'inputFile', 'excludeFile',
    'shuffleIdx', 'outputFileDir', 'modelDir', 'paraDict', 'model', 'train', 'val', 'test',
    'source_dir', 'source_root', 'output_root', 'ffmpeg_path', 'template',
    'inputDir', 'output', 'config', 'visual_config', 'task_dir', 'validation_file', 'test_file', 'train_file', 'data_file', 'parameter_file', 'evaluate', 'evaluation_output',
}


def relative_path(value, root=PROJECT_ROOT):
    if value is None or str(value).strip().lower() in {'', 'none', 'null'}:
        return value
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(root) / path
    try:
        return Path(os.path.relpath(path, root)).as_posix()
    except ValueError:
        # Windows cannot represent a path on another drive relative to the project.
        return path.resolve().as_posix()


def resolve_input_path(value):
    """Resolve the local input path supplied by the caller."""
    return Path(value).expanduser().resolve()


def display_path(value):
    if isinstance(value, (str, os.PathLike)) and Path(value).expanduser().is_absolute():
        return relative_path(value)
    return value


def display_paths(values):
    if isinstance(values, dict):
        return {key: display_paths(value) for key, value in values.items()}
    if isinstance(values, (tuple, list)):
        return [display_paths(value) for value in values]
    return display_path(values)


def normalize_paths(values):
    """Normalize parameter fields in place without changing other values."""
    if isinstance(values, dict):
        parameter = values.get('path')
        if isinstance(parameter, str) and {'old', 'new'} <= values.keys():
            for field in ('old', 'new'):
                value = values[field]
                if parameter.split('.')[-1] in PATH_KEYS and isinstance(value, (str, os.PathLike)) and value:
                    values[field] = display_path(value)
                else:
                    normalize_paths(value)
            source = values.get('source')
            if isinstance(source, str) and source.startswith(parameter + '='):
                value = values['new']
                encoded = (json.dumps(value, ensure_ascii=False) if
                           not isinstance(value, str) or source.split('=', 1)[1].startswith('"')
                           else value)
                values['source'] = parameter + '=' + encoded
        for key, value in values.items():
            if str(key).startswith('_'):
                continue
            if key in PATH_KEYS and isinstance(value, (str, os.PathLike)) and value:
                # Names such as default templates and executable names remain names.
                if Path(value).expanduser().is_absolute():
                    values[key] = relative_path(value)
                elif isinstance(value, os.PathLike):
                    values[key] = value.as_posix()
            else:
                normalize_paths(value)
    elif isinstance(values, list):
        for value in values:
            normalize_paths(value)
    return values


@contextmanager
def project_directory():
    previous = Path.cwd()
    os.chdir(PROJECT_ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


def in_project_directory(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with project_directory():
            return function(*args, **kwargs)
    return wrapped


# ==========================
# Terminal tables and model details
# ==========================
def width(value):
    return sum(0 if unicodedata.combining(c) else
               2 if unicodedata.east_asian_width(c) in {'W', 'F'} else 1
               for c in str(value))


def terminal_width():
    return max(2, shutil.get_terminal_size((120, 24)).columns)


def wrap(value, limit):
    lines, line = [], ''
    limit = max(1, limit)
    for character in str(value):
        if character == '\n':
            lines.append(line)
            line = ''
            continue
        if width(line + character) > limit:
            split = line.rfind(' ')
            if split > len(line) // 2 and character != ' ':
                lines.append(line[:split])
                line = line[split + 1:]
            else:
                lines.append(line)
                line = ''
        line += character
    return lines + [line]


def column_widths(headers, rows, available=None):
    """Measure all rows once; shrink columns only when the terminal requires it."""
    rows = list(rows)
    available = terminal_width() if available is None else available
    budget = available - 2 * (len(headers) - 1)
    natural = [max(width(line) for row in [headers, *rows]
                   for line in str(row[column]).split('\n'))
               for column in range(len(headers))]
    if sum(natural) <= budget:
        return natural

    def fit(targets, remaining):
        low, high = 0, max(natural)
        while low < high:
            middle = (low + high + 1) // 2
            if sum(min(size, middle) for size in targets) <= remaining:
                low = middle
            else:
                high = middle - 1
        sizes = [min(size, low) for size in targets]
        remaining -= sum(sizes)
        for column in sorted(range(len(sizes)),
                             key=lambda index: targets[index] - sizes[index], reverse=True):
            extra = min(remaining, targets[column] - sizes[column])
            sizes[column] += extra
            remaining -= extra
        return sizes

    # Keep option names intact whenever space remains for readable value/help columns.
    minimum_rest = sum(min(size, max(18, width(header)))
                       for size, header in zip(natural[1:], headers[1:]))
    if natural[0] + minimum_rest <= budget:
        return [natural[0], *fit(natural[1:], budget - natural[0])]
    return fit(natural, max(len(headers), budget))


def table(headers, rows, widths=None, *, sizes=None):
    rows = list(rows)
    available = terminal_width()
    if available < 72:
        lines = []
        for row in rows:
            if lines:
                lines.append('─' * available)
            for header, value in zip(headers, row):
                lines.extend(wrap(str(header) + ': ' + str(value), available))
        return '\n'.join(lines)
    sizes = column_widths(headers, rows, available) if sizes is None else sizes
    def render(row):
        cells = [wrap(value, size) for value, size in zip(row, sizes)]
        return ['  '.join((cell[i] if i < len(cell) else '') + ' ' *
                         (size - width(cell[i] if i < len(cell) else ''))
                         for cell, size in zip(cells, sizes)).rstrip()
                for i in range(max(map(len, cells)))]
    lines = render(headers)
    lines.append('─' * (sum(sizes) + 2 * (len(headers) - 1)))
    for row in rows:
        lines.extend(render(row))
    return '\n'.join(lines)



_MENU_OPTION = re.compile(r'\[(\d+|[blq?])\]')


def menu_text(options):
    """Align menu keys and labels by terminal display width in either language."""
    rows = []
    values = [options] if isinstance(options, str) else options
    for option in values:
        if isinstance(option, tuple):
            key, label = map(str, option)
            prefix = '[' + key + ']'
            label = label.strip()
            if label.startswith(prefix):
                label = label[len(prefix):].lstrip()
            rows.append((key, label))
            continue
        for line in str(option).split('\n'):
            stripped = line.lstrip()
            match = _MENU_OPTION.match(stripped)
            if match is None:
                rows.append((None, line))
                continue
            matches = list(_MENU_OPTION.finditer(stripped))
            for index, item in enumerate(matches):
                stop = matches[index + 1].start() if index + 1 < len(matches) else len(stripped)
                rows.append((item.group(1), stripped[item.end():stop].strip()))
    while rows and rows[0][0] is None and not rows[0][1].strip():
        rows.pop(0)
    while rows and rows[-1][0] is None and not rows[-1][1].strip():
        rows.pop()
    grouped_rows = []
    index = 0
    while index < len(rows):
        key, label = rows[index]
        if key == 'b' and index + 1 < len(rows) and rows[index + 1][0] == '?':
            label += '    [?] ' + rows[index + 1][1]
            index += 1
        grouped_rows.append((key, label))
        index += 1
    rows = grouped_rows
    available = max(1, terminal_width() - 1)
    key_width = max((width('[' + key + ']') for key, _ in rows if key is not None), default=0)
    lines = []
    for key, label in rows:
        if key is None:
            lines.extend(' ' + part if part else '' for part in wrap(label, available))
            continue
        token = '[' + key + ']'
        if available <= key_width + 1:
            lines.extend(' ' + part for part in wrap(token + ' ' + label, available))
            continue
        prefix = token + ' ' * (key_width - width(token) + 1)
        for index, part in enumerate(wrap(label, available - key_width - 1)):
            lines.append(' ' + (prefix if index == 0 else ' ' * (key_width + 1)) + part)
    return '\n'.join(lines)


def print_menu(*values, sep=' ', end='\n', file=None, flush=False):
    """Print an option block with the shared menu layout."""
    if len(values) == 1 and not isinstance(values[0], str):
        output = menu_text(values[0])
    else:
        output = menu_text(sep.join(map(str, values)))
    print(output, end=end, file=file, flush=flush)


def print_heading(title, max_width=40):
    """Render a shared heading without code-point based centering."""
    available = min(terminal_width(), max_width)
    rule = '═' * available
    lines = [(' ' * max(0, (available - width(line)) // 2)) + line
             for line in wrap(str(title).strip(), available)]
    print('\n' + rule + '\n' + '\n'.join(lines) + '\n' + rule)


def value_column_width():
    return max(20, terminal_width() - 9)


def indent_help_text(value, spaces=2):
    """Indent every physical help line, including terminal-width continuations."""
    limit = max(1, min(64, terminal_width() - 1))
    lines = []
    for line in str(value).split('\n'):
        if not line.strip():
            lines.append('')
            continue
        padding = ' ' * (spaces + len(line) - len(line.lstrip(' ')))
        lines.extend(padding + part for part in wrap(
            line.lstrip(' '), max(1, limit - width(padding))))
    return '\n'.join(lines)


def print_help_panel(title, body):
    """Keep guided explanation text within the frame's display width."""
    content_width = max(1, min(64, terminal_width() - 1))
    border = '─' * content_width
    print('\n┌' + border)
    for line in wrap(title, max(1, content_width - 1)):
        print('│ ' + line)
    print('├' + border)
    content = re.sub(r'\n(?:[ \t]*\n){2,}', '\n\n', str(body).strip())
    print('\n'.join(wrap(content, content_width)))
    print('└' + border)


# ==========================
# Parameter help
# ==========================
_ACTIVE_LANGUAGE = None
_MESSAGE_OVERRIDES = {}


def set_language(value=None):
    """Change the process-wide language only after an explicit selection."""
    global _ACTIVE_LANGUAGE
    if value is None:
        return language()
    selected = str(value).strip().lower()
    selected = 'cn' if selected in {'zh', 'zh_cn', 'zh-cn'} else selected
    if selected not in {'en', 'cn'}:
        raise ValueError('Unsupported interface language: ' + str(value))
    _ACTIVE_LANGUAGE = selected
    if selected == 'cn' and os.name == 'nt' and not os.environ.get('PYTHONIOENCODING'):
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8')
    return selected


def language():
    if _ACTIVE_LANGUAGE is not None:
        return _ACTIVE_LANGUAGE
    for index, value in enumerate(sys.argv[1:]):
        if value == '--lang' and index + 2 < len(sys.argv):
            return 'cn' if sys.argv[index + 2] == 'cn' else 'en'
        if value.startswith('--lang='):
            return 'cn' if value.split('=', 1)[1] == 'cn' else 'en'
    return 'en'


def language_from_args(arguments=None):
    """Use an explicit CLI selection; otherwise keep the current session language."""
    values = list(sys.argv[1:] if arguments is None else arguments)
    selected = None
    for index, value in enumerate(values):
        if value == '--':
            break
        if value == '--lang' and index + 1 < len(values):
            selected = values[index + 1]
        if value.startswith('--lang='):
            selected = value.split('=', 1)[1]
    return selected if selected is not None else language()


def t(message_key, *, _language=None, **values):
    """Render a complete JSON message in the selected language."""
    entry = _MESSAGE_OVERRIDES.get(message_key) or load_catalog().get(message_key)
    if entry is None:
        raise KeyError('Missing translation key: ' + str(message_key))
    selected = language() if _language is None else _language
    message = entry[selected]
    if not message_key.startswith('terminal_') and message_key not in {
        'config_directory_location_help_current_location',
        'matrix_parameter_current_location',
    }:
        values = {name: display_path(value) for name, value in values.items()}
    return message.format(**values) if values else message


def register_messages(messages):
    """Share complete custom message pairs without changing the language."""
    for key, entry in messages.items():
        if isinstance(entry, dict) and all(isinstance(entry.get(lang), str) for lang in ('en', 'cn')):
            _MESSAGE_OVERRIDES[key] = entry


def input_aliases(key):
    """Preserve accepted input tokens from both catalog languages."""
    entry = load_catalog()[key]
    return {token.strip() for value in entry.values() for token in value.split(',') if token.strip()}


def terminal_time(format=None):
    """Keep native English dates and use numeric dates for Chinese prompts."""
    if language() == 'cn':
        return time.strftime('%Y年%m月%d日 %H:%M:%S', time.localtime())
    return time.ctime() if format is None else time.strftime(format, time.localtime())


def format_exception(error):
    """Project messages are localized where raised; external messages stay intact."""
    return str(error)


@contextmanager
def terminal_warnings():
    """Leave third-party warning messages and filters unchanged."""
    yield


def format_argument_error(message):
    """Translate argparse diagnostics only in the Chinese interface."""
    if language() != 'cn':
        return message
    if not message.startswith(('argument ', 'unrecognized arguments: ', 'the following arguments are required: ', 'ambiguous option: ')) and re.search(r'[\u3400-\u9fff]', message):
        return message
    ambiguous = re.fullmatch(r'ambiguous option: (.+?) could match (.+)', message)
    if ambiguous:
        return t('terminal_argument_ambiguous', option=ambiguous[1], choices=ambiguous[2])
    prefixes = {
        'unrecognized arguments: ': 'terminal_argument_unknown',
        'the following arguments are required: ': 'terminal_argument_required',
    }
    for prefix, key in prefixes.items():
        if message.startswith(prefix):
            return t(key, value=message[len(prefix):])
    match = re.fullmatch(r'argument (.+?): (.+)', message)
    if match:
        option, detail = match.groups()
        choices = re.fullmatch(r'invalid choice: (.+) \(choose from (.+)\)', detail)
        invalid = re.fullmatch(r'invalid (.+) value: (.+)', detail)
        if choices:
            detail = t('terminal_argument_choice', value=choices[1], choices=choices[2])
        elif invalid:
            detail = t('terminal_argument_value', value=invalid[2])
        elif detail.startswith('not allowed with argument '):
            detail = t('terminal_argument_conflict', value=detail[len('not allowed with argument '):])
        elif detail.startswith('ignored explicit argument '):
            detail = t('terminal_argument_no_value', value=detail[len('ignored explicit argument '):])
        elif detail.startswith('expected '):
            count = re.fullmatch(r'expected (\d+) arguments?', detail)
            detail = (t('terminal_argument_count', count=count[1]) if count else
                      t('terminal_argument_one') if detail == 'expected one argument' else
                      t('terminal_argument_many') if detail == 'expected at least one argument' else
                      t('terminal_argument_expected'))
        else:
            detail = t('terminal_argument_invalid')
        return t('terminal_argument_detail', option=option, detail=detail)
    return t('terminal_argument_unknown', value=message)


class ArgumentParser(argparse.ArgumentParser):
    """Keep native parsing and English errors; localize Chinese diagnostics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if '-h' in self._option_string_actions:
            action = self._option_string_actions['-h']
            action.option_strings.append('-help')
            self._option_string_actions['-help'] = action

    def format_usage(self):
        result = super().format_usage()
        return result.replace('usage: ', t('terminal_usage') + ': ', 1) if language() == 'cn' else result

    def error(self, message):
        if language() != 'cn':
            return super().error(message)
        self.print_usage(sys.stderr)
        self.exit(2, f'{self.prog}: {t("terminal_error_label")}: {format_argument_error(message)}\n')

    def parameter_sections(self):
        """Collect this workflow's fields without importing runtime libraries."""
        groups, seen = {}, set()
        stage = getattr(self, 'reference_stage', None)
        for parser in [*getattr(self, 'parameter_help_sources', []), self]:
            for action in parser._actions:
                if action.help == argparse.SUPPRESS or action.dest == 'yes':
                    continue
                if isinstance(action, argparse._SubParsersAction):
                    groups.setdefault('help_operations', []).extend(
                        (key, '', child.description or '') for key, child in action.choices.items())
                    continue
                flags = action.option_strings or [action.dest]
                if any(flag in seen for flag in flags):
                    continue
                seen.update(flags)
                meaning = parameter_meaning('help') if action.dest == 'help' else (action.help or parameter_meaning(action.dest))
                if action.required:
                    meaning += t('help_required')
                groups.setdefault(parameter_group_key(action.dest, stage), []).append(
                    (option_name(', '.join(flags)), argument_format(action), meaning))
        sections = [(None, key, groups[key]) for key in ordered_groups(groups)]
        if stage:
            engines = parameter_reference(stage)
            requested = getattr(self, 'reference_engine', None)
            for engine, rows in engines.items():
                if requested and engine in {'matrix', 'sequence'} and engine != requested:
                    continue
                for operation in dict.fromkeys(item['operation'] for item in rows):
                    scope_groups = {}
                    for item in rows:
                        # Shared options are documented once in the public interface.
                        if item['name'] == '--yes' or item['name'] in seen or item['operation'] != operation:
                            continue
                        scope_groups.setdefault(item['group_key'], []).append(
                            (item['name'], item['format'], item['meaning']))
                    for key in ordered_groups(scope_groups):
                        sections.append(((engine, operation), key, scope_groups[key]))
        return sections

    def format_parameters(self, category='all', query=None, sizes=None):
        sections = self.parameter_sections()
        if category != 'all':
            names = (category,) if isinstance(category, str) else category
            prefixes = ['help_group_' + name.replace('-', '_') for name in names]
            sections = [(scope, key, rows) for scope, key, rows in sections
                        if key in prefixes]
        if query:
            needle = query.removeprefix('--').lower()
            exact = [row for _, _, rows in sections for row in rows
                     if row[0].removeprefix('--').lower() == needle]
            sections = [(scope, key, [row for row in rows if row in exact or
                         (not exact and (needle in row[0].lower() or needle in row[2].lower()))])
                        for scope, key, rows in sections]
        sections = [(scope, key, rows) for scope, key, rows in sections if rows]
        if not sections:
            raise ValueError(t('help_no_matching_parameters', value=query or category))
        headers = (t('help_parameter'), t('help_default_column'), t('help_meaning'))
        if sizes is None:
            sizes = column_widths(headers, [row for _, _, rows in sections for row in rows])
        lines = [*wrap(self.prog + ' · ' + t('help_parameters'), terminal_width()), '']
        grouped = {}
        for _, key, rows in sections:
            target = grouped.setdefault(key, [])
            for row in rows:
                if row not in target:
                    target.append(row)
        for key in ordered_groups(grouped):
            lines.extend((*wrap(t(key), terminal_width()), table(headers, grouped[key], sizes=sizes), ''))
        return '\n'.join(lines) + '\n'

    def parameter_categories(self):
        groups = {}
        for _, key, rows in self.parameter_sections():
            groups.setdefault(key, set()).update(row[0] for row in rows)
        return [(key.removeprefix('help_group_'), t(key), len(groups[key]))
                for key in ordered_groups(groups) if key.startswith('help_group_')]

    def format_help(self):
        if not getattr(self, 'reference_stage', None):
            return self.format_parameters()
        rows = [(name, label, str(count)) for name, label, count in self.parameter_categories()
                if name not in {'interface', 'configuration'}]
        headers = (t('help_parameter'), t('help_default_column'), t('help_meaning'))
        category_headers = (t('help_category_key'), t('help_category_label'), t('help_category_count'))
        common_rows = [row for _, key, fields in self.parameter_sections()
                       if key in {'help_group_interface', 'help_group_configuration'} for row in fields]
        sizes = column_widths(headers, [*common_rows, category_headers, *rows])
        lines = [self.format_parameters(('interface', 'configuration'), sizes=sizes).rstrip(), '']
        if rows:
            lines.extend((*wrap(t('help_category_directory') + ' ' + t('help_category_hint'), terminal_width()),
                          table(category_headers, rows, sizes=sizes), ''))
        return '\n'.join(lines) + '\n'


def argument_format(action):
    """Show a real default only; input types belong to contextual guided help."""
    if isinstance(action, argparse._HelpAction) or action.default is None or action.default == argparse.SUPPRESS:
        return ''
    value = 'en' if action.dest == 'lang' else action.default
    return json.dumps(display_path(value), ensure_ascii=False, default=str)


PARAMETER_GROUPS = (
    'help_group_interface', 'help_group_configuration', 'help_operations',
    'help_group_data', 'help_group_model', 'help_group_model_cnn',
    'help_group_model_attention', 'help_group_model_direct',
    'help_group_training', 'help_group_loss', 'help_group_optimizer',
    'help_group_scheduler', 'help_group_runtime', 'help_group_checkpoints',
    'help_group_evaluation', 'help_group_visualization',
    'help_group_visual_runtime', 'help_group_visual_samples', 'help_group_visual_style',
    'help_group_visual_trajectory', 'help_group_visual_video',
)


def ordered_groups(groups):
    return [key for key in PARAMETER_GROUPS if key in groups] + [
        key for key in groups if key not in PARAMETER_GROUPS]


def option_name(name):
    """Display a canonical long option while preserving accepted aliases."""
    names = [part.strip() for part in str(name).split(',')]
    return next((part for part in names if part.startswith('--')), '--' + names[0])


def parameter_group_key(name, stage=None):
    """Classify fields by their function, independent of the invoking filename."""
    key = option_name(name)[2:].lower().replace('-', '_')
    if key in {'help', 'lang', 'help_topic', 'help_params'}:
        return 'help_group_interface'
    if key in {'engine', 'config', 'overrides', 'set', 'set_file', 'new', 'yes'}:
        return 'help_group_configuration'
    if stage == 'visualize' and key == 'best_only':
        return 'help_group_data'
    if stage == 'predict' and key == 'training.evaluation_batch_size':
        return 'help_group_evaluation'
    if key == 'model_type':
        return 'help_group_model'
    if key in {'model_file', 'parameter_file'}:
        return 'help_group_model'
    if stage == 'visualize' and key == 'split':
        return 'help_group_visual_samples'
    if stage == 'data':
        return 'help_group_data'
    if stage == 'visualize' and key in {'device', 'dtype', 'batchsize', 'batch_size'}:
        return 'help_group_visual_runtime'
    if key.startswith(('data.', 'paths.')) or key in {
            'task_dir', 'train', 'val', 'test', 'trainfile', 'valfile', 'testfile',
            'inputfile', 'inputdir', 'outputdir', 'output_dir', 'outputfiledir', 'model',
            'validation_file', 'test_file', 'train_file', 'data_file', 'paradict', 'modelfile', 'modeldir',
            'discretefile', 'zscorenorm', 'applylog1p', 'noapplylog1p', 'applyzscore'}:
        return 'help_group_data'
    if key.startswith('model.cnn.'):
        return 'help_group_model_cnn'
    if key.startswith('model.attention.'):
        return 'help_group_model_attention'
    if key.startswith('model.direct_landmark.'):
        return 'help_group_model_direct'
    if key.startswith('model.') or key in {
            'numlm', 'modelmode', 'kernel', 'kernelkwargs', 'customkernelfile',
            'customkernelfunc', 'wperfeature', 'votepercomb'}:
        return 'help_group_model'
    if key.startswith('loss.') or key in {'elastic', 'elasticpos', 'elasticw', 'elasticvote'}:
        return 'help_group_loss'
    if key.startswith('optimizer.') or key in {
            'optmode', 'sparseopt', 'sparselr', 'sparseposlr', 'sparsewlr',
            'sparsevotelr', 'denseopt', 'denselr'}:
        return 'help_group_optimizer'
    if key.startswith('scheduler.'):
        return 'help_group_scheduler'
    if key.startswith(('runtime.', 'tmpflush')) or key in {
            'device', 'dtype', 'lmchunksize', 'checkpointchunks', 'offloaddevice',
            'expandon', 'pinoffload', 'uselinuxtmpmodels', 'uselinuxtmpframes',
            'nolinuxtmpmodels', 'nolinuxtmpframes'}:
        return 'help_group_runtime'
    if key.startswith('output.') or key in {
            'saveprocesscheckpoints', 'keeplastprocesscheckpoints', 'savenovischeckpoints',
            'checkpointinterval', 'checkpointepochs', 'processcheckpointdir'}:
        return 'help_group_checkpoints'
    if key.startswith('evaluation.') or key == 'evaluation_output':
        return 'help_group_evaluation'
    if key.startswith('visualization.'):
        suffix = key.split('.', 1)[1]
        if suffix.startswith(('video_', 'gif_', 'draw_frame', 'ffmpeg_')):
            return 'help_group_visual_video'
        if suffix in {'split', 'sample_mode', 'sample_indices', 'correct_count',
                      'incorrect_count', 'target_mode', 'target_class'} or suffix.startswith('logit_'):
            return 'help_group_visual_samples'
        if suffix.startswith(('overlay_', 'style_', 'show_delta_', 'roi_')):
            return 'help_group_visual_style'
        return 'help_group_visualization'
    if key.startswith(('landmarktrajectory', 'showlandmarktrajectory', 'hidelandmarktrajectory')):
        return 'help_group_visual_trajectory'
    if key in {'samplepointsize', 'landmarkpointsize', 'wrongpointsize', 'samplealpha',
               'landmarkalpha', 'wrongalpha', 'samplecolorpalette', 'landmarkcolorpalette',
               'classcolors', 'landmarkcolors', 'classnamemap',
               'visdpi', 'visfigsize', 'vistemplate', 'template'}:
        return 'help_group_visual_style'
    if key.startswith(('vis', 'sample', 'landmarkpoint', 'landmarkalpha', 'wrong', 'class', 'landmarkcolor')) or key in {
            'template', 'enablevis', 'disablevis', 'savevisconfig', 'numclasses',
            'fitlandmarkswithsamples', 'randomstate'}:
        return 'help_group_visualization'
    if key in {'makevideo', 'make_video', 'fps', 'frameprefix', 'output', 'name'}:
        return 'help_group_visual_video' if stage == 'visualize' else 'help_group_visualization'
    return 'help_group_training'


def parameter_group(action, stage=None):
    return t(parameter_group_key(action.dest, stage))



def parameter_meaning(key):
    meanings = {'config': 'help_interface_config', 'engine': 'help_interface_engine', 'lang': 'help_interface_lang', 'yes': 'help_interface_yes', 'help': 'help_interface_help', 'help_topic': 'help_interface_help_topic', 'overrides': 'help_interface_overrides'}
    return t(meanings[key]) if key in meanings else t('help_parameter_value', key=key)


def browse(script, lang=None):
    from common.configuration import show_commands
    stage = {'data.py': 'data', 'train.py': 'train', 'predict.py': 'predict', 'visualize.py': 'visualize'}.get(Path(script).name, 'train')
    show_commands(stage, lang, interactive=True)


def try_cli_help(argv, script):
    if '--help-topic' not in argv and not any(value.startswith('--help-topic=') for value in argv):
        return None
    from common.configuration import show_commands
    stage = Path(script).stem
    show_commands(stage, language())
    return 0

_PARAMETER_REFERENCE = None


def parameter_metadata(stage):
    """Read language-neutral field metadata without importing training libraries."""
    global _PARAMETER_REFERENCE
    if _PARAMETER_REFERENCE is None:
        path = Path(__file__).with_name('parameter_help.json')
        _PARAMETER_REFERENCE = json.loads(path.read_text(encoding='utf-8'))
    return _PARAMETER_REFERENCE.get(stage, {})


def parameter_reference(stage):
    """Resolve script-scoped help metadata in the current interface language."""
    return {
        engine: [dict(name=option_name(row['name']),
                      format=metadata_format(row),
                      meaning=t(row.get('cli_meaning_key', row['meaning_key'])), group_key=row['group_key'],
                      operation=row.get('operation'),
                      group=t(row['group_key'])) for row in rows]
        for engine, rows in parameter_metadata(stage).items()
    }


def metadata_format(row):
    """Render configured or derived defaults without displaying null."""
    if row.get('default') is None:
        return t(row['derived_default_key']) if row.get('derived_default_key') else ''
    result = json.dumps(display_path(row['default']), ensure_ascii=False, default=str)
    if row.get('default_source_key'):
        result += ' ' + t(row['default_source_key'])
    return result
