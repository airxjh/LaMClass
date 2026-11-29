#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Stage output paths and overwrite handling.

Responsibilities
----------------
- Resolve model, evaluation and visualization destinations.
- Prevent input/output collisions and manage output conflicts.
"""

from __future__ import annotations

from common.cli_help import t as _project_message

import shutil
from itertools import chain
from pathlib import Path

from common.cli_help import PROJECT_ROOT, relative_path, t as _t


# Retain the legacy model-local metric name only for overwrite cleanup.
MODEL_OUTPUTS = ('paraDict.pt', 'bestStatDict.pt', 'checkpoints/epoch_*.pt',
                 'logs/train.log', 'metrics/final_metrics.json', '.task.lock')
EVALUATION_OUTPUTS = ('validation_metrics.json', 'test_metrics.json', '.task.lock')
DATA_OUTPUTS = ('train.pt', 'val.pt', 'test.pt', 'preprocessing.json', 'split_manifest.csv')
VISUALIZATION_OUTPUTS = ('best', 'epoch_*', 'initial', 'videos', 'replay_states',
                         'visualization_summary.json')


class OutputCancelled(KeyboardInterrupt):
    """Cancel the current operation without treating existing output as an error."""


def print_output_paths(paths):
    """Report the directories written by a successfully completed operation."""
    for path in paths:
        value = relative_path(Path(path).expanduser().resolve())
        print(_t('path_output_saved', path=value), flush=True)


def default_stage_output(task_dir, stage):
    """Place stage exports beside the selected model directory."""
    task = Path(task_dir).expanduser().resolve()
    root = task.parent if task.name in {'model', 'best-only'} else task
    return root / stage


def _blocking_parents(directory, pattern):
    """Files occupying directory components needed by an output."""
    for parent in (directory, *directory.parents):
        if parent.exists() and not parent.is_dir():
            return [parent]
    parent = directory
    for part in Path(pattern).parts[:-1]:
        if any(character in part for character in '*?['):
            break
        parent = parent / part
        if parent.exists() and not parent.is_dir():
            return [parent]
    return []


def output_conflicts(directory, targets, limit=None):
    """Inspect only outputs owned by the operation being requested."""
    directory = Path(directory).expanduser().resolve()
    conflicts = []
    seen = set()
    for pattern in targets() if callable(targets) else targets:
        blocked = _blocking_parents(directory, pattern)
        for path in chain(blocked, directory.glob(pattern)):
            if path.exists() and path not in seen:
                conflicts.append(path)
                seen.add(path)
                if limit is not None and len(conflicts) >= limit:
                    return conflicts
    return conflicts


def clear_output_targets(directory, targets):
    """Replace selected artifacts without clearing their experiment parent."""
    directory = Path(directory).expanduser().resolve()
    for path in output_conflicts(directory, targets):
        if path.is_symlink() or path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)


def resolve_output_directory(directory, targets, *, stage, clear=False, forbidden_roots=()):
    """Ask to change, overwrite or cancel only when this stage will collide."""
    output = Path(directory).expanduser().resolve()
    targets = targets if callable(targets) else tuple(targets)
    while True:
        if stage == 'train' and output in {
            Path(output.anchor), Path.home().resolve(), PROJECT_ROOT, PROJECT_ROOT.parent,
        }:
            raise ValueError(_t('config_validate_entry_unsafe_directory_cannot_used_as_task_output', p0=str(output)))
        for root in forbidden_roots:
            if output.is_relative_to(Path(root).expanduser().resolve()):
                raise ValueError(_t('path_reference_output', path=relative_path(output)))
        conflicts = output_conflicts(output, targets, limit=10)
        if not conflicts:
            break
        print(_t('path_output_conflict', path=relative_path(output)), flush=True)
        for path in conflicts[:10]:
            print('  ' + relative_path(path), flush=True)
        print(_t('path_conflict_choices'), flush=True)
        choice = input(_t('choice_prompt')).strip().lower()
        if choice in {'1', 'c', 'change'}:
            value = input(_t('path_change_directory')).strip().strip("\"'")
            if value:
                output = Path(value).expanduser().resolve()
        elif choice in {'2', 'o', 'overwrite'}:
            for pattern in targets() if callable(targets) else targets:
                for path in _blocking_parents(output, pattern):
                    path.unlink()
            break
        elif choice in {'3', 'q', 'cancel'}:
            raise OutputCancelled
        else:
            print(_t('path_conflict_invalid'), flush=True)
    if clear:
        clear_output_targets(output, targets)
    return output


def evaluation_split_output(task_dir, output_root, split):
    """Keep Validation and Test exports under one evaluation root."""
    if split not in {'validation', 'test'}:
        raise ValueError(_project_message('project_check_004'))
    root = Path(output_root) if output_root is not None else default_stage_output(task_dir, 'evaluation_export')
    return root


def evaluation_metric_name(split):
    if split not in {'validation', 'test'}:
        raise ValueError(_project_message('project_check_004'))
    return split + '_metrics.json'
