#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Sequence/image training and prediction orchestration.

Responsibilities
----------------
- Coordinate settings, data preparation and model preflight checks.
- Run training or evaluate saved best weights through the common runtime.
"""

from __future__ import annotations
from common.output_paths import evaluation_split_output

import json
import sys
sys.dont_write_bytecode = True  # Keep runtime import caches out of the source tree.
from pathlib import Path
from common.cli_help import format_exception, relative_path, print_heading
from common.configuration import MODEL_PARAMETER_FILE, BEST_WEIGHT_FILE, load_model_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[3]
COMMON_CODE_DIR = PROJECT_ROOT / "src" / "common"
TRANSLATIONS_FILE = COMMON_CODE_DIR / "translations.json"


import argparse
import copy
import datetime as dt
import re
from typing import Any, Mapping, MutableMapping, Sequence

from common.data_evaluation import (
    DataPipeline,
    _format_cli_command,
    _print_cli_command,
    atomic_json,
    get_language,
    language_from_argv,
    set_language,
    t as _t,
)
from common.training.settings import (
    HELP_TOPICS,
    PROJECT_ROOT,
    BackRequested,
    ConfigError,
    ConfigManager,
    _choice,
    _confirm_output,
    _print_parameter_help,
    _progress,
    _read_existing_file,
    _read_text,
    _select_metrics,
    _yes_no,
    create_new_cli_config,
    inspect_data_tool,
    new_config_wizard,
    show_help,
    validate_config,
)
from common.training.runtime import (
    EvaluationEngine,
    ModelTrainingEngine,
    RuntimeErrorWithContext,
    TaskRuntime,
    _load_model_for_action,
    _remove_temporary_config,
    build_criterion,
    configure_precision,
    print_evaluation_result,
    resolve_device,
    resolve_model_path,
)


# ==========================
# New-task execution
#
# Prepare canonical datasets, run the model preflight, freeze the validated
# configuration, create persistent runtime state, and start formal training.
# ==========================
def run_training_config(
    manager: ConfigManager,
    config: MutableMapping[str, Any],
    config_path: Path,
    *,
    assume_yes: bool = False,
    show_command: bool = False,
) -> dict[str, Any] | None:
    """Validate, materialize, and execute one complete training task.

    Parameters
    ----------
    manager : ConfigManager
        Configuration owner used for validation, freezing, and persistence.
    config : mutable mapping
        Complete task configuration assembled by the wizard or JSON configuration.
    config_path : Path
        Configuration source or reserved path; parameter entry stays in memory.
    assume_yes : bool
        Skip the final run confirmation. Existing-directory overwrite still
        requires explicit authorization in the configuration.
    show_command : bool
        Display one equivalent command when called by a guided workflow.

    Returns
    -------
    dict or None
        Training summary, or ``None`` when the user cancels before execution.
    """
    pipeline = DataPipeline(config)
    with _progress(_t("main_run_training_config_loading_normalizing_train_validation_test_data")):
        bundle = pipeline.prepare()
    with _progress(_t("main_run_training_config_running_model_preflight_before_training")):
        preflight = ModelTrainingEngine(config, bundle, None).preflight()  # type: ignore[arg-type]
    config["model"]["route_id"] = preflight["route_id"]
    config["draft_state"]["validation_status"] = "passed"
    errors = validate_config(config)
    if errors:
        raise ConfigError("\n".join(errors))
    if show_command:
        _print_cli_command(_format_cli_command(
            PROJECT_ROOT / "src/train.py",
            ["--engine", "sequence", "--lang", get_language(), "--config",
             str(Path(config["paths"]["output_dir"]) / MODEL_PARAMETER_FILE), "--yes"],
        ))
    if not _confirm_output(config, assume_yes=assume_yes, config_path=config_path):
        from common.output_paths import OutputCancelled
        raise OutputCancelled
    ready_path = manager.temporary_path("training")
    runtime = TaskRuntime(config)
    try:
        manager.freeze(config, ready_path)
        with _progress(_t("main_run_training_config_creating_task_directory_logs_reproducibility_snapshot")):
            runtime.prepare(
                ready_path, overwrite_confirmed=bool(config["output"].get("overwrite"))
            )
    finally:
        _remove_temporary_config(ready_path, runtime.output_dir)
    try:
        loaders = pipeline.loaders(bundle)
        print(_t("main_run_training_config_training_data_model_preflight_checks_passed_starting"), flush=True)
        result = ModelTrainingEngine(config, bundle, runtime).run(*loaders)
        runtime.close(success=True)
        from common.output_paths import print_output_paths
        print_output_paths([runtime.output_dir])
        return result
    except BaseException as exc:
        runtime.fail(exc)
        runtime.close(success=False)
        raise


# ==========================
# Existing-model evaluation
#
# Load the recorded best checkpoint, optionally replace evaluation datasets,
# and calculate Test results without entering the training loop.
# ==========================
def evaluate_existing(
    manager: ConfigManager, task_dir: Path, *, assume_yes: bool = False,
    test_path: Path | None = None, output_dir: Path | None = None,
    show_command: bool = False,
    config_overrides: dict[str, Any] | None = None,
    split: str = 'test',
) -> dict[str, Any]:
    """Predict one supplied split without training, recalibration or Train loading."""
    from common.output_paths import default_stage_output, resolve_output_directory, print_output_paths
    from common.prediction_results import score_predictions, normalize_results, write_prediction_results
    saved_parameters = load_model_parameters(task_dir / MODEL_PARAMETER_FILE)
    config = copy.deepcopy(manager.load(task_dir / MODEL_PARAMETER_FILE))
    if config_overrides:
        from common.configuration import merge
        merge(config, config_overrides)
    config['task']['name'] = 'evaluation'
    config['task']['task_id'] = f'evaluation_{dt.datetime.now():%Y%m%d}'
    if test_path is not None:
        config['data']['test_path'] = relative_path(test_path.resolve())
    if not assume_yes:
        test = _read_existing_file(_t('prediction_test_file'),
                    default=config['data'].get('test_path'), required=True)
        config['data']['test_path'] = relative_path(test)
    threshold = float(config['evaluation']['threshold'].get('value', 0.5))
    if (config['task']['type'] == 'multi_label' and
            config['evaluation']['threshold'].get('mode') == 'validation_global'):
        record = saved_parameters.get('evaluation_metadata', {}).get('threshold') or {}
        if (record.get('mode') != 'validation_global' or
                not isinstance(record.get('value'), (int, float)) or
                not 0 <= float(record['value']) <= 1):
            raise RuntimeErrorWithContext(_t('prediction_threshold_missing'))
        threshold = float(record['value'])
    result_dir = resolve_output_directory(
        evaluation_split_output(task_dir, output_dir, split),
        [split + '_metrics.json'], stage='predict', forbidden_roots=[task_dir])
    config['paths']['output_dir'] = relative_path(result_dir)
    if show_command:
        _print_cli_command(_format_cli_command(PROJECT_ROOT / 'src/predict.py', [
            '--engine', 'sequence', '--lang', get_language(), '--task-dir', relative_path(task_dir),
            '--test-file', config['data']['test_path'], '--evaluation-output', relative_path(result_dir),
            '--split', split, '--yes']))
    pipeline, bundle, built = _load_model_for_action(config, task_dir / BEST_WEIGHT_FILE, test_only=True)
    device = resolve_device(config['runtime']['device'])
    built.model.to(device)
    precision = configure_precision(config, device)
    criterion, _ = build_criterion(config, bundle, device)
    evaluator = EvaluationEngine(config, bundle.label_spec.label_names, config['task']['type'])
    # The common exporter owns metrics; no Fmax sweep (even reporting-only) is needed here.
    evaluator.selected = []
    test_result = evaluator.evaluate(built.model, pipeline.test_loader(bundle), criterion,
                    device, split=split, amp=precision.autocast, threshold=threshold)
    prediction = test_result.predictions
    labels = list(prediction.label_names)
    positive = saved_parameters.get('evaluation_metadata', {}).get('report_positive_class_id',
                labels.index('malignant') if 'malignant' in labels else None)
    scores = score_predictions(prediction.target.numpy(), prediction.probability.numpy(), labels,
                multilabel=config['task']['type'] == 'multi_label', threshold=threshold,
                positive_class=positive)
    results = normalize_results(scores, split=split, label_order=labels,
                loss=test_result.loss, loss_definition=config['loss']['type'])
    write_prediction_results(result_dir, results)
    print(f'Prediction model device: {next(built.model.parameters()).device}; input device: {device}; precision: {precision.active}', flush=True)
    print({key: results[key] for key in ['acc', 'mcc', 'auc', 'precision', 'recall', 'specificity', 'f1']}, flush=True)
    print_output_paths([result_dir])
    return results



# ==========================
# Interactive application shell
#
# Render the stable first-level menu, dispatch
# user operations, and keep language switching local to the active process.
# ==========================
def interactive_main(manager: ConfigManager) -> int:
    from common.configuration import guided_json_training
    while True:
        print_heading(_t('main_interactive_main_model_training_tool'))
        options = [
            ('1', _t('main_interactive_main_new_training_task')),
            ('2', _t('ui_matrix_training_train_from_a_json_configuration')),
            ('3', _t('main_interactive_main_help')),
            ('l', _t('menu_switch_language')), ('q', _t('main_interactive_main_exit'))]
        selected = _choice(_t('main_interactive_main_main_menu'), options, allow_back=False, show_title=False)
        try:
            if selected == 'q':
                return 0
            if selected == 'l':
                set_language('cn' if get_language() == 'en' else 'en')
                from common.cli_help import set_language as set_help_language
                set_help_language(get_language())
            elif selected == '1':
                config, path = new_config_wizard(manager)
                run_training_config(manager, config, path, show_command=True)
            elif selected == '2':
                guided_json_training('sequence', get_language())
            elif selected == '3':
                show_help(manager)
        except BackRequested:
            print(_t('main_interactive_main_returned_previous_menu'))
        except (KeyboardInterrupt, EOFError):
            print(_t('main_interactive_main_operation_cancelled'))
        except Exception as exc:
            print(_t('main_interactive_main_failed', p0=(_t('terminal_error_label') if get_language() == 'cn' else type(exc).__name__), p1=format_exception(exc)), file=sys.stderr)
