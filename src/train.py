#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Model training entry points.

Responsibilities
----------------
- Load Landmark model settings and apply overrides.
- Dispatch matrix or sequence/spatial Landmark training.
"""

from __future__ import annotations

import sys
sys.dont_write_bytecode = True
from pathlib import Path

from common.cli_help import (
    in_project_directory, language as get_language, option_name, set_language, t as _t,
)
from common.configuration import (
    PROJECT_ROOT, add_field_options, base_parser, entry, engine_for,
    merge, parse_arguments, read_task_config, run_matrix_training, run_sequence_training,
    show_commands, guided_workflow, guided_training, guided_json_training,
    parameter_help_requested, inferred_training_engine,
    _matrix_option_values,
)


def build_parser(language=None, engine=None):
    """Declare the public options for this workflow."""
    parser = base_parser('train', language, engine)
    parser.add_argument('--device', default=None, help=_t('chain_device_help'))
    parser.add_argument('--new', action='store_true', help=_t('ui_configuration_create_a_sequence_image_task_using_the_original_fields'))
    parser.add_argument('--set-file', help=_t('ui_configuration_read_original_key_value_text_overrides'))
    add_field_options(parser, 'train', engine)
    return parser


@in_project_directory
def main(argv=None):
    """Select this stage's command-line or guided operation."""
    args, remaining, parser = parse_arguments('train', argv, build_parser)
    language = get_language()
    if parameter_help_requested(args, parser):
        return 0
    if args.help_topic:
        show_commands('train', language)
        return 0
    config = read_task_config(args.config) if args.config else None
    if args.set_file:
        extra = [line.strip() for line in Path(args.set_file).read_text(encoding='utf-8').splitlines()
                 if line.strip() and not line.lstrip().startswith('#')]
        args.overrides = [*extra, *args.overrides]
    if args.device is not None:
        selected_engine = engine_for(config, args.engine) if config else (args.engine or ('sequence' if args.new else inferred_training_engine(args.overrides, remaining)))
        field = 'runtime.device' if selected_engine == 'sequence' else 'device'
        args.overrides = [*args.overrides, field + '=' + args.device]
    if config:
        if args.new:
            parser.error(_t('error_configuration_use_set_for_json_overrides'))
        engine = engine_for(config, args.engine)
        if remaining:
            if engine != 'matrix':
                parser.error(_t('error_configuration_unrecognized_training_options',
                    options=' '.join(remaining)))
            config = {**config, **_matrix_option_values(remaining)}
        runner = run_matrix_training if engine == 'matrix' else run_sequence_training
        runner(config, assume_yes=args.yes, language=get_language(), overrides=args.overrides)
        return 0
    if not remaining and not args.new and not args.overrides and not args.yes:
        return guided_workflow('train', parser, [
            ('main_interactive_main_new_training_task', lambda: guided_training(args.engine)),
            ('ui_matrix_training_train_from_a_json_configuration', lambda: guided_json_training(args.engine, get_language())),
        ])
    engine = args.engine or ('sequence' if args.new else inferred_training_engine(args.overrides, remaining))
    if engine == 'matrix':
        from common.training import matrix_training as trainer
        trainer.load_trans()
        set_language(language)
        if not remaining and not args.overrides and not args.yes:
            trainer._matrix_interactive_main()
        else:
            native = trainer.get_dynamic_parser().parse_args([*remaining, '--lang', get_language()])
            run_matrix_training(vars(native), assume_yes=args.yes, language=get_language(), overrides=args.overrides)
    else:
        from common.training.settings import ConfigManager, create_new_cli_config
        from common.data_evaluation import set_language as set_runtime_language
        from common.training.sequence_training import interactive_main, run_training_config
        set_runtime_language(language)
        if remaining:
            parser.error(' '.join(remaining))
        manager = ConfigManager(PROJECT_ROOT)
        if args.new or args.overrides:
            loaded, path = create_new_cli_config(manager, args.overrides, None)
            run_training_config(manager, loaded, path, assume_yes=args.yes)
        elif args.overrides or args.yes:
            parser.error(_t('error_configuration__new_or_config_is_required'))
        else:
            interactive_main(manager)
    return 0


if __name__ == '__main__':
    raise SystemExit(entry(main))
