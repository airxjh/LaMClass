#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Saved-model visualization entry points.

Responsibilities
----------------
- Resolve model, data, plot settings and output locations.
- Dispatch matrix or sequence/image visualization.
"""

from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import copy
from pathlib import Path

from common.cli_help import in_project_directory, language as get_language, t as _t
from common.configuration import (
    add_field_options, base_parser, entry, engine_for,
    parse_arguments, read_json, read_task_config, run_sequence_visualization,
    run_matrix_visualization, show_commands, _input, guided_workflow,
    run_legacy_visualization,
    resolve_action_settings, parameter_help_requested, MODEL_PARAMETER_FILE, guided_json_input,
)


def build_parser(language=None, engine=None):
    """Declare the public options for this workflow."""
    parser = base_parser('visualize', language, engine)
    parser.add_argument('--device', default=None, help=_t('chain_device_help'))
    parser.add_argument('--task-dir', help=_t('ui_configuration_trained_task_directory'))
    parser.add_argument('--model', dest='model_file', help=_t('matrix_visual_cli_model'))
    parser.add_argument('--paraDict', '--parameters', dest='parameter_file', help=_t('matrix_visual_cli_para_dict'))
    parser.add_argument('--model-type', choices=('matrix', 'landmark3d', 'landmark4d', 'cnn', 'attention'), help=_t('workflow_model_type_auto'))
    parser.add_argument('--train-file', help=_t('workflow_train_file_optional'))
    parser.add_argument('--validation-file', help=_t('ui_configuration_replacement_validation_path'))
    parser.add_argument('--test-file', help=_t('ui_configuration_replacement_test_path'))
    parser.add_argument('--output-dir', help=_t('ui_configuration_visualization_output_directory'))
    parser.add_argument('--template', help=_t('workflow_template_optional'))
    parser.add_argument('--data-file', help=_t('workflow_selected_data_file'))
    parser.add_argument('--split', choices=('train', 'val', 'test', 'all'), help=_t('workflow_visual_split'))
    parser.add_argument('--best-only', action='store_true', help=_t('path_best_model_only'))
    parser.add_argument('--token-umap', action='store_true',
                        help='Render joint token/landmark UMAP for sequence or image models')
    parser.add_argument('--color-by', dest='token_color_by', choices=('sample', 'position'),
                        help='Token color grouping for token UMAP')
    parser.add_argument('--position-mode', dest='token_position_mode', choices=('exact', 'region'),
                        help='Exact token-index or spatial/time-region grouping')
    parser.add_argument('--position-bins', dest='token_position_bins', type=int,
                        help='Number of token position regions (default 8)')
    parser.add_argument('--projection-reference', dest='token_projection_reference',
                        choices=('final', 'first', 'pooled'), help='Shared UMAP reference frame')
    parser.add_argument('--token-stage', type=int,
                        help='Feature stage index entering LandMark, -1 for last')
    parser.add_argument('--token-sample-count', type=int,
                        help='Number of samples used for token UMAP')
    parser.add_argument('--token-sample-seed', type=int,
                        help='Fixed sample-selection seed')
    parser.add_argument('--token-checkpoint-dir',
                        help='Directory of intermediate checkpoints for trajectory UMAP')
    parser.add_argument('--token-max-checkpoints', type=int,
                        help='Maximum checkpoint frames, 0/all by default')
    parser.add_argument('--token-umap-video', action='store_true',
                        help='Encode token UMAP frames to MP4')
    parser.add_argument('--token-umap-gif', action='store_true',
                        help='Encode token UMAP frames to GIF')
    parser.add_argument('--token-video-fps', type=float,
                        help='Movie/GIF frame rate (default 6)')
    parser.add_argument('--no-progress', action='store_true',
                        help='Disable terminal progress bar')
    add_field_options(parser, 'visualize', engine)
    return parser


@in_project_directory
def main(argv=None):
    """Select this stage's command-line or guided operation."""
    args, remaining, parser = parse_arguments('visualize', argv, build_parser)
    language = get_language()
    if parameter_help_requested(args, parser):
        return 0
    if args.help_topic:
        show_commands('visualize', language)
        return 0
    config = read_json(args.config) if args.config else None
    config = resolve_action_settings(args, config, 'visualize')
    if not args.task_dir and (args.parameter_file or args.model_file):
        args.task_dir = str(Path(args.parameter_file or args.model_file).parent)
    if remaining and remaining[0] in {'recover', 'recover-dir', 'video', 'template'}:
        return run_legacy_visualization(args, remaining, config)
    if args.task_dir:
        if remaining:
            parser.error(' '.join(remaining))
        saved = read_task_config(args.parameter_file or Path(args.task_dir) / MODEL_PARAMETER_FILE)
        runner = run_matrix_visualization if engine_for(saved, args.engine) == 'matrix' else run_sequence_visualization
        runner(args, config)
        return 0
    if remaining or args.config or args.overrides or args.yes:
        parser.error(' '.join(remaining) or _t('workflow_required_field', field='task_dir'))

    def guided_run(from_json=False):
        selected = copy.deepcopy(args)
        loaded = {}
        if from_json:
            selected.config, loaded = guided_json_input()
            loaded = resolve_action_settings(selected, loaded, 'visualize')
        if not selected.task_dir and (selected.parameter_file or selected.model_file):
            selected.task_dir = str(Path(selected.parameter_file or selected.model_file).parent)
        selected.task_dir = selected.task_dir or _input(_t('ui_configuration_trained_task_directory'), get_language())
        if not selected.task_dir:
            return
        saved = read_task_config(selected.parameter_file or Path(selected.task_dir) / MODEL_PARAMETER_FILE)
        engine = engine_for(saved, selected.engine)
        if not selected.config:
            default = 'src/common/resources/visualization/default.json' if engine == 'matrix' else 'src/common/resources/visualization/sequence.json'
            selected.config = _input(_t('workflow_template_optional'), get_language(), default)
            if selected.config == 'default':
                selected.config = default
            loaded = read_json(selected.config)
        from common.output_paths import default_stage_output
        selected.output_dir = _input(_t('ask_output_dir'), get_language(),
                                     selected.output_dir or str(default_stage_output(selected.task_dir, 'visualization_export')))
        selected.show_command = True
        runner = run_matrix_visualization if engine == 'matrix' else run_sequence_visualization
        runner(selected, loaded)

    return guided_workflow('visualize', parser, [
        ('ui_configuration_render_visualization', guided_run),
        ('workflow_visualize_json', lambda: guided_run(True)),
    ])


if __name__ == '__main__':
    raise SystemExit(entry(main))
