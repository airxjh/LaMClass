#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Data preparation entry points.

Responsibilities
----------------
- Read local matrices, sequences and images for conversion or splitting.
- Collect command-line or guided settings and select the processing device.
"""

from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import importlib
import json
import copy
from pathlib import Path

from common.cli_help import in_project_directory, language as get_language, t as _t
from common.configuration import (
    PROJECT_ROOT, assignments, base_parser, command_arguments,
    entry, parse_arguments, read_json, show_commands,
    guided_workflow, parameter_help_requested, guided_json_input,
)


def build_parser(language=None, engine=None):
    """Declare the public options for this workflow."""
    parser = base_parser('data', language, engine)
    parser.add_argument('--device', default=None, help=_t('chain_device_help'))
    parser.add_argument('--output-dir', help=_t('data_output_directory'))
    parser.add_argument('--archive-member', help=_t('data_source_archive_member'))
    parser.add_argument('--input-format', choices=('BF', 'BLD', 'BCHW'), help=_t('ui_configuration_input_format'))
    parser.add_argument('--input-layout', choices=('BF', 'BLD', 'BDL', 'BCHW', 'BHWC', 'BHW'), help=_t('data_tensor_help_input_layout'))
    parser.add_argument('--source-type', choices=('array', 'images', 'sequences'), help=_t('data_tensor_help_source_type'))
    parser.add_argument('--label-file', help=_t('data_tensor_help_label_file'))
    parser.add_argument('--image-mode', choices=('RGB', 'L', 'preserve'), help=_t('data_tensor_help_image_mode'))
    parser.add_argument('--image-size', nargs=2, type=int, metavar=('HEIGHT', 'WIDTH'), help=_t('data_tensor_help_image_size'))
    parser.add_argument('--image-scale', choices=('none', 'unit'), help=_t('data_tensor_help_image_scale'))
    parser.add_argument('--feature-field', help=_t('data_tensor_help_feature_field'))
    parser.add_argument('--label-field', help=_t('data_tensor_help_label_field'))
    parser.add_argument('--file-column', help=_t('data_tensor_help_file_column'))
    parser.add_argument('--inspect-data', help=_t('ui_configuration_inspect_a_data_file'))
    parser.add_argument('--inspect-format', choices=('auto', 'BF', 'BLD', 'BCHW'), default='auto', help=_t('ui_configuration_input_format'))
    parser.add_argument('--full-scan', action='store_true', help=_t('ui_configuration_scan_the_complete_dataset'))
    return parser


def run_processing(config, overrides=()):
    from common.data_compute import processing_device
    config = copy.deepcopy(config)
    requested = config.pop('device', None)
    filtered = []
    for key, value in assignments(overrides):
        if key == 'device':
            requested = value
        else:
            filtered.append(key + '=' + json.dumps(value))
    overrides = filtered
    with processing_device(requested):
        from common.datasets.dataset_process import processing_defaults
        values = copy.deepcopy(config.get('dataset', config))
        for key, value in assignments(overrides):
            values[key] = value
        values = processing_defaults(values)
        if values.get('inputFormat'):
            from common.datasets.dataset_process import run_processing as convert
            return convert(values)
        from common.datasets import dataset_cli
        loaded = {'option': '1', 'excludeFile': None, 'outputFileNum': 3,
                  'modelType': 'cls', 'labelName': 'target', 'valScale': None,
                  'outputDir': 'runs/data', 'applyLog1p': False, 'inspectFeatures': True}
        loaded.update(values)
        for key, value in assignments(overrides):
            if key not in dataset_cli.get_workflow() and key not in {'seed', 'inspectFeatures'}:
                raise ValueError(_t('workflow_unknown_field', field=key))
            loaded[key] = value
        loaded['option'] = str(loaded['option'])
        for key in ('valScale', 'outputFileName'):
            if isinstance(loaded.get(key), list):
                loaded[key] = ','.join(map(str, loaded[key]))
        if not loaded.get('inputFile'):
            raise ValueError(_t('workflow_required_field', field='inputFile'))
        dataset_cli.validate_args_in_cli(loaded)
        dataset_cli.execute_from_engine(loaded)




def guided_main(parser):
    def general():
        from common.datasets import dataset_cli
        from common.configuration import _guided_choice
        selected = _guided_choice(_t('ui_configuration_input_format'), [('BF', 'BF (CSV)'), ('tensor', 'BF / BLD / BCHW')])
        if selected == 'BF':
            dataset_cli._interactive_dataset_task()
        else:
            dataset_cli._interactive_tensor_task()

    def inspect():
        from common.datasets import dataset_cli
        dataset_cli._interactive_dataset_inspection()

    def from_json():
        _path, loaded = guided_json_input()
        run_processing(loaded)

    return guided_workflow('data', parser, [
        ('guided_general_processing', general), ('guided_dataset_inspection', inspect),
        ('workflow_data_json', from_json),
    ])



@in_project_directory
def main(argv=None):
    """Select this stage's command-line or guided operation."""
    args, remaining, parser = parse_arguments('data', argv, build_parser)
    language = get_language()
    if parameter_help_requested(args, parser):
        return 0
    if args.help_topic:
        show_commands('data', language)
        return 0
    config = read_json(args.config) if args.config else None
    from common.data_compute import processing_device
    configured_device = config.pop('device', None) if isinstance(config, dict) else None
    if args.device is not None:
        args.overrides = [v for v in args.overrides if v.partition('=')[0].strip() != 'device']
    with processing_device(args.device if args.device is not None else configured_device):
        if args.engine:
            parser.error(_t('error_configuration_data_preparation_does_not_select_a_model'))
        configured_format = (config or {}).get('dataset', config or {}).get('inputFormat')
        if args.input_format or configured_format:
            from common.datasets.dataset_process import parse_options
            cfg = copy.deepcopy((config or {}).get('dataset', config or {}))
            cfg.update(parse_options(remaining))
            for key, name in [('archiveMember','archive_member'), ('inputFormat','input_format'), ('inputLayout','input_layout'),
                ('sourceType','source_type'), ('labelFile','label_file'), ('imageMode','image_mode'),
                ('imageSize','image_size'), ('imageScale','image_scale'), ('featureField','feature_field'),
                ('labelField','label_field'), ('fileColumn','file_column')]:
                value = getattr(args, name)
                if value is not None:
                    cfg[key] = value
            if args.output_dir:
                cfg['outputDir'] = args.output_dir
            run_processing(cfg, args.overrides)
            return 0
        if args.inspect_data:
            from common.training.settings import ConfigManager
            from common.data_evaluation import DataPipeline, set_language as set_runtime_language
            set_runtime_language(language)
            loaded = ConfigManager(PROJECT_ROOT).initial()
            loaded['data']['input_format'] = None if args.inspect_format == 'auto' else args.inspect_format
            print(json.dumps(DataPipeline(loaded).inspect(Path(args.inspect_data), full=args.full_scan), ensure_ascii=False, indent=2))
            return 0
        if config is not None or args.overrides:
            if remaining:
                parser.error(_t('error_configuration_use_set_for_json_overrides'))
            run_processing(config or {}, args.overrides)
        elif remaining:
            from common.datasets import dataset_cli
            with command_arguments([*remaining, '--lang', get_language()], 'data'):
                dataset_cli.main()
        else:
            return guided_main(parser)
        return 0


if __name__ == '__main__':
    raise SystemExit(entry(main))
