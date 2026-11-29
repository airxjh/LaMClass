#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Saved-model prediction entry points.

Responsibilities
----------------
- Resolve model artifacts and the requested validation or test split.
- Dispatch evaluation and write the standard metric export.
"""

from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import copy
from pathlib import Path

from common.cli_help import in_project_directory, language as get_language, t as _t
from common.configuration import (
    base_parser, entry, parse_arguments, run_prediction, show_commands, _input, read_json,
    guided_workflow, parameter_help_requested, resolve_action_settings, read_task_config, MODEL_PARAMETER_FILE,
    add_field_options, guided_json_input, saved_split_path,
)


def build_parser(language=None, engine=None):
    """Declare the public options for this workflow."""
    parser = base_parser('predict', language, engine)
    parser.add_argument('--device', default=None, help=_t('chain_device_help'))
    parser.add_argument('--task-dir', help=_t('ui_configuration_trained_task_directory'))
    parser.add_argument('--test-file', help=_t('ui_configuration_replacement_test_path'))
    parser.add_argument('--evaluation-output', '--output-dir', dest='evaluation_output', help=_t('ui_configuration_independent_evaluation_output_directory'))
    parser.add_argument('--model-type', choices=('matrix', 'landmark3d', 'landmark4d', 'cnn', 'attention'), help=_t('workflow_model_type_auto'))
    parser.add_argument('--split', choices=('test', 'validation'), default='test', help=_t('prediction_split_help'))
    add_field_options(parser, 'predict', engine)
    return parser


@in_project_directory
def main(argv=None):
    """Select this stage's command-line or guided operation."""
    args, remaining, parser = parse_arguments('predict', argv, build_parser)
    language = get_language()
    if parameter_help_requested(args, parser):
        return 0
    if args.help_topic:
        show_commands('predict', language)
        return 0
    config = read_json(args.config) if args.config else None
    config = resolve_action_settings(args, config, 'predict')
    if remaining:
        parser.error(' '.join(remaining))
    if args.task_dir:
        run_prediction(args, config)
        return 0
    if args.config or args.overrides or args.yes:
        parser.error(_t('workflow_required_field', field='task_dir'))

    def guided_run(from_json=False):
        selected = copy.deepcopy(args)
        loaded = {}
        if from_json:
            selected.config, loaded = guided_json_input()
            loaded = resolve_action_settings(selected, loaded, 'predict')
        selected.task_dir = selected.task_dir or _input(_t('ui_configuration_trained_task_directory'), get_language())
        if not selected.task_dir:
            return
        saved = read_task_config(Path(selected.task_dir) / MODEL_PARAMETER_FILE)
        test = saved_split_path(saved, selected.split)
        selected.test_file = _input(_t('prediction_test_file'), get_language(), selected.test_file or test)
        from common.output_paths import default_stage_output
        selected.evaluation_output = _input(_t('ui_configuration_independent_evaluation_output_directory'), get_language(),
                                            selected.evaluation_output or str(default_stage_output(selected.task_dir, 'evaluation_export')))
        run_prediction(selected, loaded, show_command=True)

    return guided_workflow('predict', parser, [
        ('ui_configuration_prediction_evaluation', guided_run),
        ('workflow_predict_json', lambda: guided_run(True)),
    ])


if __name__ == '__main__':
    raise SystemExit(entry(main))
