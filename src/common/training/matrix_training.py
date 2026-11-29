#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Matrix-model training and saved-model evaluation.

Responsibilities
----------------
- Prepare data, optimizers and epoch execution for dense or sparse models.
- Manage checkpoints, optional visualization and final evaluation exports.
"""

from common.cli_help import t as _project_message


from common.cli_help import format_exception, language as get_language, set_language as set_ui_language, t as _translate, register_messages, input_aliases, print_menu, print_heading
import os
import sys
sys.dont_write_bytecode = True  # Keep runtime import caches out of the source tree.
import json
from pathlib import Path
from common.output_paths import evaluation_split_output
from common.cli_help import relative_path, normalize_paths, display_path, resolve_input_path, terminal_time
import random
import datetime as dt
import subprocess
import shlex

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CODE_ROOT = PROJECT_ROOT / "src"
COMMON_CODE_DIR = CODE_ROOT / "common"
TRANSLATIONS_FILE = COMMON_CODE_DIR / "translations.json"
DEFAULT_OUTPUT_DIR = str(PROJECT_ROOT / "results" / "runs" / "manual_run" / "model")

if not any(value in sys.argv[1:] for value in ('-h', '--help', '-help')):
    print(_translate("msg_loading_required_libs"), flush=True)

import argparse
import pickle
import os
import sys
import json
import importlib.util
import hashlib
import ast
import torch
import time
import tempfile
import shutil
import atexit
from sklearn import metrics
from sklearn.metrics import accuracy_score, matthews_corrcoef
import pandas as pd
import numpy as np
import math
from common.models import matrix as repo
from common.datasets import dataset_process as dataProcess
# Existing .pt datasets may contain pickle references to the former module.
from common.configuration import (
    register_pickle_modules, save_model_parameters, model_parameter_values,
    read_task_config, load_model_parameters,
)
register_pickle_modules(dataProcess, repo)
def _visual_function(module_name, function_name):
    def call(*args, **kwargs):
        from importlib import import_module
        module = import_module('common.visualization.' + module_name)
        setter = 'set_umap_language' if module_name == 'rendering' else 'set_visual_language'
        getattr(module, setter)(get_language(), TRANS_MAP)
        return getattr(module, function_name)(*args, **kwargs)
    return call


def set_visual_language(lang=None, trans_map=None):
    set_ui_language(lang)
    if trans_map is not None:
        register_messages(trans_map)


def set_umap_language(lang=None, trans_map=None):
    set_visual_language(lang, trans_map)


LandmarkUMAPVisualizer = _visual_function('rendering', 'LandmarkUMAPVisualizer')
collect_predictions = _visual_function('rendering', 'collect_predictions')
create_umap_video = _visual_function('rendering', 'create_umap_video')
build_visual_config = _visual_function('settings', 'build_visual_config')
save_visual_config = _visual_function('settings', 'save_visual_config')
print_visual_config_summary = _visual_function('settings', 'print_visual_config_summary')
interactive_configure = _visual_function('settings', 'interactive_configure')
list_templates = _visual_function('settings', 'list_templates')
cli_overrides_from_args = _visual_function('settings', 'cli_overrides_from_args')
parse_override_string = _visual_function('settings', 'parse_override_string')

# ==========================
# Bilingual Interface Catalog
# ==========================
TRANS_MAP = {}

# Load translation mappings from translations.json into TRANS_MAP.
def load_trans():
    global TRANS_MAP

    try:
        from common.cli_help import load_catalog
        TRANS_MAP = load_catalog(TRANSLATIONS_FILE)

    except Exception as e:
        print(_t('matrix_training_config_load_failed').format(error=format_exception(e)))
        TRANS_MAP = {}

    set_visual_language(get_language(), TRANS_MAP)
    set_umap_language(get_language(), TRANS_MAP)

# Return the translated message for the current language.
def _t(key):
    return _translate(key)


# ==========================
# Contextual Help and Interactive Navigation
# ==========================
# Keep user guidance separate from the numerical training path. Descriptions
# come from the bilingual catalog, while model and optimizer behaviour remains
# owned by the original implementation below.
_STEP_HELP_KEYS = {
    'trainFile': 'train_file_desc', 'valFile': 'val_file_desc',
    'testFile': 'test_file_desc', 'outputDir': 'train_output_dir_desc',
    'discreteFile': 'matrix_help_discrete_mode', 'modelMode': 'matrix_help_model_mode',
    'kernel': 'matrix_help_kernel', 'kernelKwargs': 'matrix_help_kernel_kwargs',
    'customKernelFile': 'matrix_help_custom_kernel_file',
    'customKernelFunc': 'matrix_help_custom_kernel_func',
    'numLM': 'matrix_help_num_landmarks', 'lmChunkSize': 'matrix_help_landmark_chunk',
    'checkpointChunks': 'matrix_help_checkpoint_chunks',
    'updateMu': 'matrix_help_update_mu', 'updateStd': 'matrix_help_update_std',
    'zScoreNorm': 'matrix_help_zscore', 'wPerFeature': 'matrix_help_weight_per_feature',
    'votePerComb': 'matrix_help_vote_per_combination',
    'elasticMode': 'matrix_help_regularization_mode',
    'elastic': 'matrix_help_regularization_global',
    'elasticPos': 'matrix_help_regularization_position',
    'elasticW': 'matrix_help_regularization_weight',
    'elasticVote': 'matrix_help_regularization_vote',
    'sparseOpt': 'matrix_help_sparse_optimizer',
    'sparseLR': 'matrix_help_sparse_parameters',
    'sparsePosLR': 'matrix_help_position_parameters',
    'sparseWLR': 'matrix_help_weight_parameters',
    'sparseVoteLR': 'matrix_help_vote_parameters',
    'denseOpt': 'matrix_help_dense_optimizer',
    'denseLR': 'matrix_help_dense_parameters',
    'batchSize': 'matrix_help_batch_size',
    'gradAccumSteps': 'matrix_help_grad_accum',
    'epoches': 'matrix_help_epochs', 'earlyStopThres': 'matrix_help_early_stop',
    'device': 'matrix_help_device', 'dtype': 'matrix_help_dtype',
}


def _help_panel(title, body):
    from common.cli_help import print_help_panel
    print_help_panel(title, body)


def _show_step_help(key, prompt=None, values=None):
    """Show the same parameter fields used by the searchable help catalog."""
    action = _training_parameter_actions().get(key)
    if action is None:
        description = _t(_STEP_HELP_KEYS[key]) if key in _STEP_HELP_KEYS else (prompt or key)
        fallback_defaults = {'askTest': 'n'}
        action = argparse.Namespace(choices=None, nargs=None, type=None, const=None,
                                    help=description, option_strings=[],
                                    default=fallback_defaults.get(key))
    _training_parameter_detail(key, action, values)

# Return the optimizer parameter template string for a given optimizer name.
def get_opt_template(name):
    templates = {
        "SparseAdam": "lr=0.01, betas=(0.9, 0.999), eps=1e-08",
        "Adagrad": "lr=0.01, lr_decay=0, weight_decay=0, initial_accumulator_value=0, eps=1e-10",
        "SGD": "lr=0.01, momentum=0, dampening=0, weight_decay=0, nesterov=False",
        "AdamW": "lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.01, amsgrad=False",
        "Adam": "lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False",
        "RMSprop": "lr=0.001, alpha=0.99, eps=1e-08, weight_decay=0, momentum=0, centered=False"
    }
    return templates.get(name, "lr=0.01")

# ==========================
# Original Guided Training Flow
# ==========================
# Step definition.
class Step:
    """One validated input step and its next transition in a guided workflow."""

    def __init__(self, key, prompt_key, validate_fn, next_step):
        self.key, self.prompt_key, self.validate_fn, self.next_step = key, prompt_key, validate_fn, next_step

# Workflow engine definition.
class FlowEngine:
    """Run reversible guided steps while retaining validated answers."""

    def __init__(self, steps_dict, start_key):
        self.steps, self.current_key, self.history, self.data = steps_dict, start_key, [], {}

    def start(self):
        res = {}
        current_key = self.current_key
        while current_key:
            title_key = f"title_{current_key}"
            title_str = _t(title_key)
            if title_str == title_key: 
                title_str = current_key.upper()

            if res.get('modelMode') == 'dense':
                title_str = title_str.replace(_t("word_sparse"), _t("word_core_weight"))
            print(f"\n--- {title_str} ---")
            step = self.steps[current_key]

            if current_key == "discreteFile":
                print(_t("discrete_config_title"))
                print_menu(" [1] " + _t("discrete_option_auto"))
                print_menu(" [2] " + _t("discrete_option_manual"))
                
                msg_opt3 = _t("discrete_option_none")
                print_menu(f" [3] {msg_opt3}")

                print_menu(_t('matrix_prompt_nav') + '\n')
                sub_choice = input(_t("choice_prompt")).strip()
                if sub_choice == '?':
                    _show_step_help(current_key, values=res)
                    continue
                if sub_choice.lower() == 'b':
                    if self.history:
                        current_key = self.history.pop()
                        continue
                    raise _MatrixBack
                if sub_choice not in ['1', '2', '3']:
                    print(f"[!] " + _t("invalid_choice"))
                    continue
                
                if sub_choice == '1':
                    print(_t("scan_data"))
                    tmp_path = "discrete_config.csv"
                    generate_discrete_template(res['trainFile'], res['outputDir'], tmp_path)
                    print(f"\n[!] " + _t("discrete_config_generated"))
                    print("-" * 50)
                    print(_t("manual_check_guide"))
                    print("-" * 50)
                    input(_t("press_enter_to_continue"))
                    res['discreteFile'] = os.path.join(res['outputDir'], tmp_path)
                    res['discreteMask'], res['discreteNumList'] = load_discrete_csv(res['discreteFile'])
                elif sub_choice == '2':
                    loaded = {}
                    def checked_discrete(path):
                        loaded['data'] = _matrix_guided_discrete(path)
                        return path
                    try:
                        csv_path = _matrix_input(
                            _t('train_step_discreteFile'), _t('drag_csv_prompt'), path=True,
                            description=_t('discrete_file_desc'), validator=checked_discrete)
                    except _MatrixBack:
                        continue
                    res['discreteFile'] = csv_path
                    res['discreteMask'], res['discreteNumList'] = loaded['data']
                elif sub_choice == '3':
                    res['discreteFile'] = 'None'
                    res['discreteMask'] = []
                    res['discreteNumList'] = []
                    msg_all_cont = _t("msg_all_continuous")
                    print(f"[*] {msg_all_cont}")

                if sub_choice in ['1', '2']:
                    print(f"[*] " + _t("loaded_count") + f": {len(res['discreteMask'])}")
                    if len(res['discreteMask']) > 500:
                        print(_t("warn_over").format(len(res['discreteMask'])))
                        print(_t("warn_over_prompt"))
                 
                self.history.append(current_key)
                current_key = step.next_step
                continue

            if current_key == "elasticMode":
                print_menu(" [1] " + _t("elastic_mode_global"))
                print_menu(" [2] " + _t("elastic_mode_custom"))

                print_menu(_t('matrix_prompt_nav') + '\n')

                sub_choice = input(_t("choice_prompt")).strip()
                if sub_choice == '?':
                    _show_step_help(current_key, values=res)
                    continue
                if sub_choice.lower() == 'b':
                    if self.history:
                        current_key = self.history.pop()
                        continue
                    raise _MatrixBack
                if sub_choice not in ['1', '2']:
                    print(f"[!] " + _t("invalid_choice"))
                    continue

                if sub_choice == '1':
                    res['elasticMode'] = 'global'
                    self.history.append(current_key)
                    current_key = 'elastic'
                    continue
                elif sub_choice == '2':
                    res['elasticMode'] = 'custom'
                    self.history.append(current_key)
                    current_key = 'elasticPos'
                    continue
            
            if current_key == "optMode":
                res['optMode'] = 'global'
                self.history.append(current_key)
                current_key = 'sparseOpt'
                continue
            
            if current_key in ['sparseLR', 'sparsePosLR', 'sparseWLR', 'sparseVoteLR']:
                opt_name = res.get('sparseOpt', 'SparseAdam')
                print("\n[*] " + _t("msg_opt_template"))
                print("    " + get_opt_template(opt_name))
            elif current_key == 'denseLR':
                opt_name = res.get('denseOpt', 'AdamW')
                print("\n[*] " + _t("msg_opt_template"))
                print("    " + get_opt_template(opt_name))

            prompt = step.prompt_key
            if callable(prompt):
                prompt = prompt(res)
            val = input(f"{prompt}\n{_t('matrix_prompt_nav')}\n>> ").strip()
                
            if val == '?':
                _show_step_help(current_key, prompt, res)
                continue
            if val.lower() == 'b':
                if self.history:
                    current_key = self.history.pop()
                    continue
                raise _MatrixBack

            processed_val, result = step.validate_fn(val, res)

            if not processed_val:
                print(f" [!] {result}")
                continue

            res[current_key] = result
            if current_key == 'kernel':
                if result == 'custom':
                    step.next_step = 'customKernelFile'
                else:
                    step.next_step = 'kernelKwargs'

            if current_key == 'customKernelFile':
                step.next_step = 'customKernelFunc'

            if current_key == 'customKernelFunc':
                step.next_step = 'kernelKwargs'

            if current_key == 'askTest':
                if result in ['n', 'no', '0', 'false']:
                    res['testFile'] = None
                    self.history.append(current_key)
                    current_key = 'outputDir'
                    continue
                else:
                    self.history.append(current_key)
                    current_key = 'testFile'
                    continue
            if current_key == 'zScoreNorm':
                if res.get('modelMode', 'dense') == 'sparse':
                    step.next_step = 'offloadDevice'
                else:
                    step.next_step = 'wPerFeature'
            
            elif current_key in ['elastic', 'elasticVote']:
                if res.get('modelMode', 'dense') == 'sparse':
                    step.next_step = 'optMode'
                else:
                    step.next_step = 'denseOpt'

            elif current_key == 'sparseOpt':
                if res.get('optMode', 'global') == 'global':
                    step.next_step = 'sparseLR'
                else:
                    step.next_step = 'sparsePosLR'

            elif current_key in ['sparseLR', 'sparseVoteLR']:
                step.next_step = 'batchSize'
            
            elif current_key == 'denseLR':
                step.next_step = 'batchSize'

            self.history.append(current_key)
            current_key = step.next_step
        return res

# Extract and normalize input features from the model for forward pass.
@torch.no_grad()
def extract_input_feature(model, x):

    if hasattr(model, '_make_batch_index'):
        batch = model._make_batch_index(x)
        feat = batch.x_continue
    else:
        feat = x.float()
        if hasattr(model, 'continue_idx'):
            feat = feat.index_select(1, model.continue_idx.to(x.device))

        if hasattr(model, 'mu') and hasattr(model, 'std'):
            feat = (feat - model.mu.to(x.device)) / (model.std.to(x.device).clamp_min(1e-6))

    return feat

# ==========================
# Original Training, Validation, and Visualization Core
# ==========================
# Generate a discrete-feature configuration file.
def generate_discrete_template(train_file, output_dir, out_path="discrete_config.csv"):
    os.makedirs(output_dir, exist_ok=True)
    with open(train_file, 'rb') as f:
        ds = dataProcess.load_dataset(f.name)

    data = []
    for i in range(ds.x.shape[1]):
        col_data = ds.x[:, i]
        valid_data = col_data[~np.isnan(col_data)]
        u_vals = np.sort(np.unique(valid_data))
        u_count = len(u_vals)

        is_int = np.all(np.mod(u_vals, 1) == 0)
        if not is_int or u_count <= 1 or u_count > 500:
            continue

        starts_at_zero = (u_vals.min() == 0)

        is_continuous = (u_vals.max() == u_count - 1)

        if starts_at_zero and is_continuous:
            data.append({"index": i, "name": ds.featureNames[i], "dim": int(u_count)})

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(output_dir, "discrete_config_all.csv"), index=False, encoding='utf-8-sig')
    if not df.empty:
        df = df.head(10)
    df.to_csv(os.path.join(output_dir, out_path), index=False, encoding='utf-8-sig')

# Load discrete-feature indices and dimensions from CSV.
def load_discrete_csv(csv_path):
    df = pd.read_csv(csv_path)
    return df['index'].tolist(), df['dim'].tolist()

# Validate the model and return metrics.
def validate(model, valDL, dtype, device):
    totalLoss, totalLoss_ce, totalLoss_reg, dataLen = 0, 0, 0, 0
    oriLabels, predLabels = [], []
    model.eval()
    with torch.no_grad():
        for x, y in valDL:
            x, y = x.to(dtype).to(device), y.to(device)
            dataLen += x.size(0)
            loss, logits, details = model(x, y, return_details=True)
            totalLoss_ce += details['loss_ce'].detach().cpu().item()
            totalLoss_reg += details['loss_reg'].detach().cpu().item()
            oriLabels += list(y.cpu().numpy())
            predLabels += list(torch.argmax(logits, dim=1).cpu().numpy())
    return {
        'loss_ce': totalLoss_ce / dataLen,
        'loss_reg': totalLoss_reg / dataLen,
        'acc': accuracy_score(oriLabels, predLabels),
        'mcc': matthews_corrcoef(oriLabels, predLabels)
    }

# Pad text by display width for aligned console output.
def pad_to_width(text, width, align='left'):

    from common.cli_help import width as display_width
    padding = max(0, width - display_width(text))
    if align == 'left':
        return text + ' ' * padding
    else:
        return ' ' * padding + text

# Print training metrics for the current epoch.
def printTraining(e,opt_d,totalLoss,totalLoss_ce,totalLoss_reg,metrics,bestEpoch,bestValLoss):
    w = [22, 22, 22, 22, 22, 22]
    print(_t('log_epoch').format(e, opt_d.param_groups[0]['lr']), end="            ")
    print(terminal_time("%a %b %d %H:%M:%S %Y"))
    header = (
        f"{pad_to_width(_t('log_trainLoss'),w[0])} | "
        f"{pad_to_width(_t('log_trainCE'),w[1])} | "
        f"{pad_to_width(_t('log_trainReg'),w[2])} | "
        f"{pad_to_width(_t('log_valLoss'),w[3])} | "
        f"{pad_to_width(_t('log_valAcc'),w[4])} | "
        f"{pad_to_width(_t('log_valMCC'),w[5])} | "
    )
    print(header)

    values = (
        f"{totalLoss:<{w[0]}.16f} | "
        f"{totalLoss_ce:<{w[1]}.16f} | "
        f"{totalLoss_reg:<{w[2]}.16f} | "
        f"{metrics['loss_ce']:<{w[3]}.16f} | "
        f"{metrics['acc']:<{w[4]}.16f} | "
        f"{metrics['mcc']:<{w[5]}.3f} | "
    )
    print(values)
    print(f"{_t('msg_curr_best')} {bestEpoch} {bestValLoss:.16f}\n")

# Quote command-line values safely.
def _cmd_quote_value(val):
    if val is None:
        return None

    if isinstance(val, bool):
        return "True" if val else "False"

    if isinstance(val, (list, tuple)):
        return " ".join(str(x) for x in val)

    if isinstance(val, dict):
        return "'" + json.dumps(val, ensure_ascii=False) + "'"

    s = str(val)

    if s == "":
        return '""'

    if any(ch.isspace() for ch in s) or any(ch in s for ch in ['"', "'", "{", "}", "[", "]", ",", "#"]):
        return '"' + s.replace('"', '\\"') + '"'

    return s

# Append one CLI argument if value is not None.
def _append_arg(cmd, name, value):
    if value is None:
        return cmd

    q = _cmd_quote_value(value)

    if q is None:
        return cmd

    return cmd + f"--{name} {q} "

# Append visualization arguments only to the task command.
def _append_visual_args_to_repro_cmd(repro_cmd, cfg):
    """
    Append visualization settings to the equivalent command and map
    enableVisualization to the actual
    --enableVis or --disableVis command-line flags.
    """
    visual_cfg = cfg.get("visualConfig", {}) or {}
    enable_vis = bool(cfg.get("enableVisualization", visual_cfg.get("enable_visualization", False)))

    if enable_vis:
        repro_cmd += "--enableVis "
    else:
        repro_cmd += "--disableVis "
        if cfg.get("saveNoVisCheckpoints", False):
            repro_cmd += "--saveNoVisCheckpoints "
            repro_cmd = _append_arg(repro_cmd, "checkpointInterval", cfg.get("checkpointInterval"))
            repro_cmd = _append_arg(repro_cmd, "checkpointEpochs", cfg.get("checkpointEpochs"))
            repro_cmd = _append_arg(repro_cmd, "processCheckpointDir", cfg.get("processCheckpointDir"))
        return repro_cmd

    # Map visualization configuration fields to their training CLI names.
    visual_arg_map = [
        ("template", "visTemplate"),
        ("vis_interval", "visInterval"),
        ("fps", "visFps"),
        ("video_name", "visVideoName"),
        ("sample_point_size", "samplePointSize"),
        ("landmark_point_size", "landmarkPointSize"),
        ("wrong_point_size", "wrongPointSize"),
        ("landmark_trajectory_interval", "landmarkTrajectoryInterval"),
        ("landmark_trajectory_window", "landmarkTrajectoryWindow"),
        ("landmark_trajectory_alpha", "landmarkTrajectoryAlpha"),
        ("landmark_trajectory_linewidth", "landmarkTrajectoryLinewidth"),
        ("landmark_trajectory_fade_out", "landmarkTrajectoryFadeOut"),
        ("landmark_trajectory_fade_basis", "landmarkTrajectoryFadeBasis"),
        ("landmark_trajectory_fade_rule", "landmarkTrajectoryFadeRule"),
        ("landmark_trajectory_fade_time_unit", "landmarkTrajectoryFadeTimeUnit"),
        ("landmark_trajectory_fade_alpha_scale", "landmarkTrajectoryFadeAlphaScale"),
        ("sample_alpha", "sampleAlpha"),
        ("landmark_alpha", "landmarkAlpha"),
        ("wrong_alpha", "wrongAlpha"),
        ("dpi", "visDpi"),
        ("figsize", "visFigsize"),
        ("sample_color_palette", "sampleColorPalette"),
        ("landmark_color_palette", "landmarkColorPalette"),
        ("class_colors", "classColors"),
        ("landmark_colors", "landmarkColors"),
        ("class_name_map", "classNameMap"),
        ("make_video", "makeVideo"),
        ("tmp_flush_every_n_frames", "tmpFlushEveryNFrames"),
        ("tmp_flush_free_ratio", "tmpFlushFreeRatio"),
        ("tmp_flush_min_free_gb", "tmpFlushMinFreeGb"),
    ]

    # Preserve path and override settings already present in the task config.
    top_level_visual_args = [
        ("saveVisConfig", "saveVisConfig"),
        ("visOverrides", "visOverrides"),
    ]

    for cfg_key, arg_name in top_level_visual_args:
        value = cfg.get(cfg_key)
        repro_cmd = _append_arg(repro_cmd, arg_name, value)

    if "use_linux_tmp_frames" in visual_cfg:
        if bool(visual_cfg.get("use_linux_tmp_frames")):
            repro_cmd += "--useLinuxTmpFrames "
        else:
            repro_cmd += "--noLinuxTmpFrames "

    if "show_landmark_trajectory" in visual_cfg:
        if bool(visual_cfg.get("show_landmark_trajectory")):
            repro_cmd += "--showLandmarkTrajectory "
        else:
            repro_cmd += "--hideLandmarkTrajectory "

    for visual_key, arg_name in visual_arg_map:
        if visual_key not in visual_cfg:
            continue

        value = visual_cfg.get(visual_key)

        if visual_key == "figsize" and isinstance(value, (list, tuple)):
            value = ",".join(str(x) for x in value)

        repro_cmd = _append_arg(repro_cmd, arg_name, value)

    return repro_cmd


# Format parsed kernel kwargs back into beginner-friendly key=value,key=value form.
def format_kernel_kwargs_for_cli(kwargs):
    if not kwargs:
        return ""
    if isinstance(kwargs, str):
        return kwargs.strip()
    if not isinstance(kwargs, dict):
        return str(kwargs)

    parts = []
    for key in sorted(kwargs.keys()):
        value = kwargs[key]
        if value is None:
            value_text = "None"
        elif isinstance(value, bool):
            value_text = "True" if value else "False"
        else:
            value_text = str(value)
        parts.append(f"{key}={value_text}")
    return ",".join(parts)

# Print one equivalent command for guided matrix training.
def show_training_command(cfg):
    normalize_paths(cfg)

    parser = get_dynamic_parser()
    defaults = {action.dest: action.default for action in parser._actions}

    command_keys = [
        'trainFile', 'valFile', 'testFile', 'outputDir', 'modelMode', 'kernel', 'kernelKwargs',
        'customKernelFile', 'customKernelFunc', 'numLM', 'lmChunkSize', 'checkpointChunks', 'discreteFile',
        'sparseOpt', 'sparseLR', 'sparsePosLR', 'sparseWLR', 'sparseVoteLR',
        'denseOpt', 'denseLR',
        'updateMu', 'updateStd', 'zScoreNorm', 'offloadDevice', 'expandOn', 'pinOffload',
        'wPerFeature', 'votePerComb', 'elastic', 'elasticPos', 'elasticW',
        'elasticVote', 'batchSize', 'gradAccumSteps', 'epoches', 'earlyStopThres', 'device', 'dtype', 'seed',
    ]
    repro_cmd = _matrix_command('--lang', get_language()) + ' '

    # Add ordinary training arguments to the reproducible command.
    force_include_keys = {'kernel'}
    if cfg.get('kernel') == 'custom':
        force_include_keys.update({'customKernelFile', 'customKernelFunc'})

    for k in command_keys:
        if k not in cfg:
            continue

        if k == 'testFile' and cfg.get('askTest') == 'n':
            continue

        if k == 'askTest':
            continue

        val = cfg[k]
        if k == 'kernelKwargs':
            val = cfg.get('kernelKwargs') or format_kernel_kwargs_for_cli(cfg.get('kernel_kwargs', {}))
            if str(val).strip() == "":
                continue

        default_val = defaults.get(k)

        if str(val) == str(default_val) and k not in force_include_keys:
            continue

        if k in ['elastic', 'elasticPos', 'elasticW', 'elasticVote']:
            if val is not None:
                repro_cmd += f"--{k} {val[0]} {val[1]} "
        else:
            repro_cmd = _append_arg(repro_cmd, k, val)

    if cfg.get('saveInitialState', False):
        repro_cmd += "--saveInitialState "
    if cfg.get('checkpointEpochBase', 0):
        repro_cmd = _append_arg(repro_cmd, 'checkpointEpochBase', cfg['checkpointEpochBase'])
    if cfg.get('saveProcessCheckpoints', False):
        repro_cmd += "--saveProcessCheckpoints "
        for key in ('checkpointInterval', 'checkpointEpochs', 'processCheckpointDir'):
            repro_cmd = _append_arg(repro_cmd, key, cfg.get(key))
    elif cfg.get('saveInitialState', False):
        repro_cmd = _append_arg(repro_cmd, 'processCheckpointDir', cfg.get('processCheckpointDir'))

    # Append visualization arguments in one place.
    repro_cmd = _append_visual_args_to_repro_cmd(repro_cmd, cfg)

    # Append Linux temporary model-cache settings.
    if bool(cfg.get('useLinuxTmpModels', False)):
        repro_cmd += "--useLinuxTmpModels "
        repro_cmd = _append_arg(repro_cmd, "tmpFlushEveryNModelSaves", cfg.get('tmpFlushEveryNModelSaves'))
        repro_cmd = _append_arg(repro_cmd, "tmpFlushFreeRatio", cfg.get('tmpFlushFreeRatio'))
        repro_cmd = _append_arg(repro_cmd, "tmpFlushMinFreeGb", cfg.get('tmpFlushMinFreeGb'))

    from common.data_evaluation import _print_cli_command
    _print_cli_command(repro_cmd.rstrip() + " --yes")

# Check if discrete feature count exceeds limit and exit if necessary.
def _guard_discrete_overflow(cfg):
    if len(cfg.get('discreteNumList', [])) > 20:
        print(_t("err_too_many_discrete").format(len(cfg['discreteNumList'])))
        print(_t("err_overflow_edit_csv"))
        sys.exit(1)

# Create output directory and set model save paths in config.
def _prepare_output_paths(cfg):
    out_dir = cfg.get('outputDir', DEFAULT_OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    cfg['bestDictSavePath'] = os.path.join(out_dir, 'bestStatDict.pt')
    cfg['paraDictSavePath'] = os.path.join(out_dir, 'paraDict.pt')
    cfg['processCheckpointDir'] = cfg.get('processCheckpointDir') or os.path.join(out_dir, 'checkpoints')
    return out_dir

# Load training and validation datasets from pickle files.
def _load_train_val_datasets(cfg):
    with open(cfg['trainFile'], 'rb') as f:
        trDS = dataProcess.load_dataset(f.name)
    with open(cfg['valFile'], 'rb') as f:
        vaDS = dataProcess.load_dataset(f.name)
    mapping = dataProcess.classification_label_mapping(trDS)
    dataProcess.align_classification_labels(vaDS, mapping)
    cfg['_matrix_label_mapping'] = mapping
    return trDS, vaDS

# Extract number of classes and class names from training dataset.
def _resolve_class_info(trDS):
    if hasattr(trDS, 'y'):
        dataProcess.classification_label_mapping(trDS)
    if hasattr(trDS, 'y'):
        unique_labels = np.unique(trDS.y)
        calculated_numCls = len(unique_labels)
        if unique_labels.min() > 0:
            print(_t("warn_labels_start").format(unique_labels.min()))
    else:
        all_labels = [trDS[i][1].item() for i in range(len(trDS))]
        calculated_numCls = len(set(all_labels))

    num_cls = calculated_numCls
    if hasattr(trDS, 'label_mapping'):
        class_names = trDS.label_mapping
    else:
        class_names = {i: f'Class {i}' for i in range(num_cls)}

    return num_cls, class_names


# Parse user-specified epoch list such as '5,20,50' or '5 20 50'.
def _parse_checkpoint_epoch_list(text):
    if text is None:
        return set()

    if isinstance(text, (list, tuple, set)):
        raw_items = list(text)
    else:
        clean = str(text).strip().replace("，", ",").replace(";", ",").replace(" ", ",")
        if clean == "":
            return set()
        raw_items = clean.split(",")

    epochs = set()
    for item in raw_items:
        s = str(item).strip()
        if not s:
            continue
        try:
            e = int(s)
            if e >= 0:
                epochs.add(e)
        except ValueError:
            print(_t("warn_invalid_checkpoint_epoch").format(value=s))

    return epochs

# Configure checkpoint saving when real-time visualization is disabled.
def _configure_no_visual_checkpoints(cfg, out_dir):
    cfg['processCheckpointDir'] = cfg.get('processCheckpointDir') or os.path.join(out_dir, 'checkpoints')

    # If visualization is enabled, process checkpoint saving is unnecessary.
    if cfg.get('enableVisualization', False):
        cfg['saveNoVisCheckpoints'] = False
        return

    # CLI mode: respect command-line options and do not ask again.
    if cfg.get('_visual_from_cli', False):
        cfg['saveNoVisCheckpoints'] = bool(cfg.get('saveNoVisCheckpoints', False))
        cfg['checkpointInterval'] = int(cfg.get('checkpointInterval', 0) or 0)
        cfg['checkpointEpochs'] = cfg.get('checkpointEpochs', '') or ''
        return

    # Interactive mode: ask only once when visualization has been disabled.
    if not sys.stdin.isatty() or cfg.get('_checkpoint_prompt_done', False):
        cfg['saveNoVisCheckpoints'] = bool(cfg.get('saveNoVisCheckpoints', False))
        cfg['checkpointInterval'] = int(cfg.get('checkpointInterval', 0) or 0)
        cfg['checkpointEpochs'] = cfg.get('checkpointEpochs', '') or ''
        return

    cfg['_checkpoint_prompt_done'] = True

    ans = input(
        "\n" + _t(
            "prompt_save_no_vis_checkpoints")
    ).strip().lower()

    if ans not in ['y', 'yes', '1', 'true']:
        cfg['saveNoVisCheckpoints'] = False
        cfg['checkpointInterval'] = 0
        cfg['checkpointEpochs'] = ''
        return

    cfg['saveNoVisCheckpoints'] = True

    print("\n" + _t("prompt_checkpoint_save_mode"))
    print_menu(" [1] " + _t("checkpoint_mode_interval"))
    print_menu(" [2] " + _t("checkpoint_mode_epochs"))
    print_menu(" [3] " + _t("checkpoint_mode_both"))

    mode = input(_t("choice_prompt")).strip()

    interval = 0
    epochs = ''

    if mode in ['1', '3']:
        while True:
            interval_text = input(
                _t("prompt_checkpoint_interval")
            ).strip()
            try:
                interval = int(interval_text)
                if interval > 0:
                    break
                print(_t("err_num_gt_0"))
            except ValueError:
                print(_t("err_enter_num"))

    if mode in ['2', '3']:
        epochs = input(
            _t("prompt_checkpoint_epochs")
        ).strip()
        # Normalize now to remove invalid values before preview / command generation.
        epochs = ",".join(str(e) for e in sorted(_parse_checkpoint_epoch_list(epochs)))

    if mode not in ['1', '2', '3']:
        print(_t("invalid_choice"))
        cfg['saveNoVisCheckpoints'] = False
        cfg['checkpointInterval'] = 0
        cfg['checkpointEpochs'] = ''
        return

    cfg['checkpointInterval'] = interval
    cfg['checkpointEpochs'] = epochs

    print(
        _t(
            "msg_no_vis_checkpoint_enabled").format(path=cfg['processCheckpointDir'])
    )

# Configure optional landmark trajectories after the UMAP editor has finished.
def _configure_landmark_trajectory_after_umap_config(cfg, visual_cfg):
    if not isinstance(visual_cfg, dict) or not visual_cfg.get('enable_visualization', False):
        return visual_cfg

    # Scripted runs use the resolved command-line or configuration-file values.
    if cfg.get('_visual_from_cli', False) or not sys.stdin.isatty():
        return visual_cfg

    if cfg.get('_landmark_trajectory_prompt_done', False):
        return visual_cfg

    cfg['_landmark_trajectory_prompt_done'] = True
    yes_values = input_aliases('input_matrix_training_1_on_t_true_y_yes')
    answer = input("\n" + _t("prompt_enable_landmark_trajectory")).strip().lower()

    if answer not in yes_values:
        visual_cfg['show_landmark_trajectory'] = False
        visual_cfg['landmark_trajectory_interval'] = 1
        visual_cfg['landmark_trajectory_window'] = 1
        print(_t("msg_landmark_trajectory_disabled"))
        return visual_cfg

    visual_cfg['show_landmark_trajectory'] = True

    while True:
        raw = input(_t("prompt_landmark_trajectory_interval")).strip() or '1'
        try:
            interval = int(raw)
            if interval <= 0:
                raise ValueError
        except (TypeError, ValueError):
            print(_t("err_landmark_trajectory_interval"))
            continue
        visual_cfg['landmark_trajectory_interval'] = interval
        break

    while True:
        raw = input(_t("prompt_landmark_trajectory_window")).strip() or '1'
        try:
            window = int(raw)
            if window <= 0:
                raise ValueError
        except (TypeError, ValueError):
            print(_t("err_landmark_trajectory_window"))
            continue
        visual_cfg['landmark_trajectory_window'] = window
        break

    visual_cfg['landmark_trajectory_fade_out'] = None
    visual_cfg['landmark_trajectory_fade_basis'] = 'epoch'
    visual_cfg['landmark_trajectory_fade_rule'] = 'before'
    visual_cfg['landmark_trajectory_fade_time_unit'] = 'seconds'
    visual_cfg['landmark_trajectory_fade_alpha_scale'] = 0.25

    # Fade configuration is ordered by basis, unit, threshold, rule, and opacity.
    while True:
        while True:
            raw = input(_t("prompt_landmark_trajectory_fade_basis")).strip().lower() or '1'
            if raw in input_aliases('input_matrix_training_1_e_epoch'):
                fade_basis = 'epoch'
                break
            if raw in input_aliases('input_umap_cli_2_t_time'):
                fade_basis = 'time'
                break
            print(_t("err_landmark_trajectory_fade_basis"))

        fade_time_unit = 'seconds'
        if fade_basis == 'time':
            while True:
                raw = input(_t("prompt_landmark_trajectory_fade_time_unit")).strip().lower() or '1'
                if raw in input_aliases('input_matrix_training_1_s_sec_second_seconds_secs'):
                    fade_time_unit = 'seconds'
                    break
                if raw in input_aliases('input_matrix_training_2_m_min_mins_minute_minutes'):
                    fade_time_unit = 'minutes'
                    break
                print(_t("err_landmark_trajectory_fade_time_unit"))

        unit_desc = (_t("word_epoch") if fade_basis == 'epoch'
                     else _t("word_minute") if fade_time_unit == 'minutes'
                     else _t("word_second"))
        raw = input(_t("prompt_landmark_trajectory_fade_out").format(unit=unit_desc)).strip()

        if raw == '' or raw.lower() in input_aliases('input_matrix_training_false_none_null_off'):
            visual_cfg['landmark_trajectory_fade_out'] = None
            fade_desc = _t("msg_landmark_trajectory_fade_none")
            break

        try:
            fade_out = float(raw)
            if fade_out < 0:
                raise ValueError
        except (TypeError, ValueError):
            print(_t("err_landmark_trajectory_fade_out"))
            continue

        visual_cfg['landmark_trajectory_fade_out'] = fade_out
        if fade_out == 0:
            visual_cfg['show_landmark_trajectory'] = False
            print(_t("msg_landmark_trajectory_fade_off"))
            print(_t("msg_landmark_trajectory_disabled"))
            return visual_cfg

        while True:
            raw = input(_t("prompt_landmark_trajectory_fade_rule").format(
                threshold=fade_out, unit=unit_desc)).strip().lower() or '1'
            if raw in input_aliases('input_matrix_training_1_absolute_before'):
                fade_rule = 'before'
                break
            if raw in input_aliases('input_umap_cli_2_after'):
                fade_rule = 'after'
                break
            print(_t("err_landmark_trajectory_fade_rule"))

        while True:
            raw = input(_t("prompt_landmark_trajectory_fade_alpha_scale")).strip() or '0.25'
            try:
                fade_alpha_scale = float(raw)
                if not 0.0 <= fade_alpha_scale <= 1.0:
                    raise ValueError
            except (TypeError, ValueError):
                print(_t("err_landmark_trajectory_fade_alpha_scale"))
                continue
            break

        visual_cfg['landmark_trajectory_fade_basis'] = fade_basis
        visual_cfg['landmark_trajectory_fade_rule'] = fade_rule
        visual_cfg['landmark_trajectory_fade_time_unit'] = fade_time_unit
        visual_cfg['landmark_trajectory_fade_alpha_scale'] = fade_alpha_scale
        fade_desc = _t("msg_landmark_trajectory_fade_enabled").format(
            fade_out=fade_out,
            basis=fade_basis,
            rule=fade_rule,
            time_unit=fade_time_unit,
            alpha_scale=fade_alpha_scale,
        )
        break

    if visual_cfg['landmark_trajectory_window'] == 1:
        window_desc = _t("msg_landmark_trajectory_window_full")
    else:
        window_desc = _t("msg_landmark_trajectory_window_recent").format(
            window=visual_cfg['landmark_trajectory_window'])

    print(_t("msg_landmark_trajectory_enabled").format(
        interval=visual_cfg['landmark_trajectory_interval'],
        window=visual_cfg['landmark_trajectory_window'],
        window_desc=window_desc,
    ))
    print(fade_desc)
    return visual_cfg

# Return whether the current epoch should be saved as a process checkpoint.
def _should_save_process_checkpoint(cfg, epoch):
    enabled = bool(cfg.get('saveProcessCheckpoints', False)) or (
        not cfg.get('enableVisualization', False) and cfg.get('saveNoVisCheckpoints', False)
    )
    if not enabled:
        return False

    interval = int(cfg.get('checkpointInterval', 0) or 0)
    source = cfg.get('checkpointEpochs', '')
    if cfg.get('_process_checkpoint_epoch_source') != source or '_process_checkpoint_epoch_set' not in cfg:
        cfg['_process_checkpoint_epoch_source'] = source
        cfg['_process_checkpoint_epoch_set'] = _parse_checkpoint_epoch_list(source)
    epoch_set = cfg['_process_checkpoint_epoch_set']

    checkpoint_epoch = int(epoch) + int(cfg.get('checkpointEpochBase', 0) or 0)
    if interval > 0 and checkpoint_epoch % interval == 0:
        return True

    if checkpoint_epoch in epoch_set:
        return True

    return False

# Ask whether to use Linux tmp frame cache for visualization frames.
def _configure_linux_tmp_frame_cache_interactive(visual_cfg):
    if os.name != 'posix' or not os.path.isdir('/dev/shm'):
        visual_cfg['use_linux_tmp_frames'] = False
        return visual_cfg

    current_use = bool(visual_cfg.get('use_linux_tmp_frames', False))
    default_ans = 'y' if current_use else 'n'

    print("\n" + _t(
        "linux_tmp_frame_cache_intro"))

    ans = input(
        _t(
            "prompt_use_linux_tmp_frames")
    ).strip().lower()

    if ans == "":
        ans = default_ans

    use_tmp = ans in ['y', 'yes', '1', 'true']
    visual_cfg['use_linux_tmp_frames'] = use_tmp

    if not use_tmp:
        print(_t(
            "linux_tmp_frame_cache_disabled"))
        return visual_cfg

    while True:
        default_n = int(visual_cfg.get('tmp_flush_every_n_frames', 20) or 20)
        text = input(_t(
            "prompt_tmp_flush_every_n_frames") + f" [{default_n}]: ").strip()

        if text == "":
            value = default_n
            break

        try:
            value = int(text)
            if value < 0:
                raise ValueError
            break
        except ValueError:
            print(_t(
                "err_tmp_flush_every_n_frames"))

    visual_cfg['tmp_flush_every_n_frames'] = value
    visual_cfg.setdefault('tmp_flush_free_ratio', 0.15)
    visual_cfg.setdefault('tmp_flush_min_free_gb', 1.0)

    print(_t(
        "linux_tmp_frame_cache_enabled"))


    return visual_cfg

# Return whether Linux /dev/shm tmp cache is available.
def _linux_tmp_cache_available():
    return os.name == 'posix' and os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK)

# Ask whether to use Linux tmp cache for model files.
def _configure_linux_tmp_model_cache_interactive(cfg):
    if not _linux_tmp_cache_available():
        cfg['useLinuxTmpModels'] = False
        return cfg

    current_use = bool(cfg.get('useLinuxTmpModels', False))
    default_ans = 'y' if current_use else 'n'

    print("\n" + _t(
        "linux_tmp_model_cache_intro"))

    ans = input(_t(
        "prompt_use_linux_tmp_models")).strip().lower()

    if ans == "":
        ans = default_ans

    use_tmp = ans in ['y', 'yes', '1', 'true']
    cfg['useLinuxTmpModels'] = use_tmp

    if not use_tmp:
        print(_t(
            "linux_tmp_model_cache_disabled"))
        return cfg

    while True:
        default_n = int(cfg.get('tmpFlushEveryNModelSaves', 1) or 1)
        text = input(_t(
            "prompt_tmp_flush_every_n_model_saves") + f" [{default_n}]: ").strip()

        if text == "":
            value = default_n
            break

        try:
            value = int(text)
            if value < 0:
                raise ValueError
            break
        except ValueError:
            print(_t(
                "err_tmp_flush_every_n_model_saves"))

    cfg['tmpFlushEveryNModelSaves'] = value
    cfg.setdefault('tmpFlushFreeRatio', 0.15)
    cfg.setdefault('tmpFlushMinFreeGb', 1.0)

    print(_t(
        "linux_tmp_model_cache_enabled"))

    return cfg

# Ask once whether to use Linux /dev/shm tmp cache for frames and/or model files.
def _configure_linux_tmp_cache_interactive(cfg):
    if not _linux_tmp_cache_available():
        visual_cfg = cfg.get('visualConfig', {}) or {}
        visual_cfg['use_linux_tmp_frames'] = False
        cfg['visualConfig'] = visual_cfg
        cfg['useLinuxTmpModels'] = False
        return cfg

    visual_cfg = cfg.get('visualConfig', {}) or {}
    has_visualization = bool(visual_cfg.get('enable_visualization', cfg.get('enableVisualization', False)))

    print("\n" + _t(
        "linux_tmp_cache_detected_title"))
    print_menu("[1] " + _t("linux_tmp_cache_option_none"))
    print_menu("[2] " + _t("linux_tmp_cache_option_frames"))
    print_menu("[3] " + _t("linux_tmp_cache_option_models"))
    print_menu("[4] " + _t("linux_tmp_cache_option_both"))

    while True:
        choice = input(_t("choice_prompt")).strip()
        if choice == "":
            choice = "1"
        if choice in {"1", "2", "3", "4"}:
            break
        print(_t("invalid_choice"))

    use_frames = choice in {"2", "4"}
    use_models = choice in {"3", "4"}

    if use_frames and not has_visualization:
        print(_t(
            "linux_tmp_cache_frames_ignored_no_vis"))
        use_frames = False

    visual_cfg['use_linux_tmp_frames'] = bool(use_frames)
    cfg['useLinuxTmpModels'] = bool(use_models)

    if use_frames:
        while True:
            default_n = int(visual_cfg.get('tmp_flush_every_n_frames', 20) or 20)
            text = input(_t(
                "prompt_tmp_flush_every_n_frames") + f" [{default_n}]: ").strip()

            if text == "":
                value = default_n
                break

            try:
                value = int(text)
                if value < 0:
                    raise ValueError
                break
            except ValueError:
                print(_t(
                    "err_tmp_flush_every_n_frames"))

        visual_cfg['tmp_flush_every_n_frames'] = value
        visual_cfg.setdefault('tmp_flush_free_ratio', 0.15)
        visual_cfg.setdefault('tmp_flush_min_free_gb', 1.0)

    if use_models:
        while True:
            default_n = int(cfg.get('tmpFlushEveryNModelSaves', 1) or 1)
            text = input(_t(
                "prompt_tmp_flush_every_n_model_saves") + f" [{default_n}]: ").strip()

            if text == "":
                value = default_n
                break

            try:
                value = int(text)
                if value < 0:
                    raise ValueError
                break
            except ValueError:
                print(_t(
                    "err_tmp_flush_every_n_model_saves"))

        cfg['tmpFlushEveryNModelSaves'] = value
        cfg.setdefault('tmpFlushFreeRatio', 0.15)
        cfg.setdefault('tmpFlushMinFreeGb', 1.0)

    if not use_frames and not use_models:
        print(_t(
            "linux_tmp_cache_disabled_all"))
    elif use_frames and use_models:
        print(_t(
            "linux_tmp_cache_enabled_both"))
    elif use_frames:
        print(_t(
            "linux_tmp_cache_enabled_frames_only"))
    else:
        print(_t(
            "linux_tmp_cache_enabled_models_only"))

    cfg['visualConfig'] = visual_cfg
    cfg['enableVisualization'] = bool(visual_cfg.get('enable_visualization', cfg.get('enableVisualization', False)))
    return cfg

# Initialize /dev/shm cache for model files while preserving final output paths.
def _init_linux_tmp_model_cache(cfg):
    if not bool(cfg.get('useLinuxTmpModels', False)):
        return

    if not _linux_tmp_cache_available():
        cfg['useLinuxTmpModels'] = False
        print(_t(
            "model_tmp_cache_unavailable"))
        return

    if cfg.get('_tmp_model_dir'):
        return

    try:
        tmp_dir = tempfile.mkdtemp(prefix='lm_model_files_', dir='/dev/shm')
        cfg['_tmp_model_dir'] = tmp_dir
        cfg['_tmp_model_pending'] = {}
        cfg['_tmp_model_save_count'] = 0
        cfg['_tmp_model_atexit_registered'] = True
        atexit.register(_flush_linux_tmp_model_cache, cfg, True)

        print(_t(
            "model_tmp_cache_enabled").format(tmp_dir=tmp_dir, out_dir=cfg.get('outputDir', DEFAULT_OUTPUT_DIR)))

    except Exception as e:
        cfg['useLinuxTmpModels'] = False
        print(_t(
            "model_tmp_cache_failed").format(err=format_exception(e)))

# Convert a final model path into a safe path inside the Linux tmp model cache.
def _tmp_model_path_for(cfg, final_path):
    tmp_dir = cfg.get('_tmp_model_dir')
    if not tmp_dir:
        return final_path

    final_abs = os.path.abspath(final_path)
    out_abs = os.path.abspath(cfg.get('outputDir', DEFAULT_OUTPUT_DIR))

    try:
        rel = os.path.relpath(final_abs, out_abs)
        if rel.startswith('..') or os.path.isabs(rel):
            rel = os.path.basename(final_abs)
    except Exception:
        rel = os.path.basename(final_abs)

    safe_rel = rel.replace(os.sep, '__')
    return os.path.join(tmp_dir, safe_rel)

# Register a model file cached in /dev/shm so it can be moved back later.
def _record_tmp_model_file(cfg, tmp_path, final_path):
    if not cfg.get('_tmp_model_dir'):
        return

    pending = cfg.setdefault('_tmp_model_pending', {})
    pending[os.path.abspath(tmp_path)] = os.path.abspath(final_path)
    cfg['_tmp_model_save_count'] = int(cfg.get('_tmp_model_save_count', 0) or 0) + 1

    flush_every = int(cfg.get('tmpFlushEveryNModelSaves', 1) or 0)
    if flush_every > 0 and cfg['_tmp_model_save_count'] % flush_every == 0:
        print(_t(
            "model_tmp_cache_periodic_flush"))
        _flush_linux_tmp_model_cache(cfg, final=False)
        return

    try:
        usage = shutil.disk_usage(cfg['_tmp_model_dir'])
        free_ratio = usage.free / max(1, usage.total)
        min_ratio = float(cfg.get('tmpFlushFreeRatio', 0.15) or 0.15)
        min_free_gb = float(cfg.get('tmpFlushMinFreeGb', 1.0) or 1.0)
        free_gb = usage.free / (1024 ** 3)

        if free_ratio < min_ratio or free_gb < min(min_free_gb, usage.total / (1024 ** 3) * 0.05):
            print(_t(
                "model_tmp_cache_low_space"))
            _flush_linux_tmp_model_cache(cfg, final=False)
    except Exception as e:
        print(_t(
            "model_tmp_cache_check_failed").format(err=format_exception(e)))
        _flush_linux_tmp_model_cache(cfg, final=False)

# Move cached model files from /dev/shm back to their original final paths.
def _flush_linux_tmp_model_cache(cfg, final=False):
    pending = dict(cfg.get('_tmp_model_pending', {}) or {})
    if not pending:
        if final:
            tmp_dir = cfg.get('_tmp_model_dir')
            if tmp_dir and os.path.isdir(tmp_dir):
                try:
                    os.rmdir(tmp_dir)
                except OSError:
                    pass
        return 0

    moved = 0
    for tmp_path, final_path in pending.items():
        try:
            if not os.path.exists(tmp_path):
                cfg.get('_tmp_model_pending', {}).pop(tmp_path, None)
                continue

            os.makedirs(os.path.dirname(os.path.abspath(final_path)) or '.', exist_ok=True)
            shutil.move(tmp_path, final_path)
            cfg.get('_tmp_model_pending', {}).pop(tmp_path, None)
            moved += 1
        except Exception as e:
            print(_t(
                "model_tmp_cache_flush_failed_one").format(tmp_path=tmp_path, final_path=final_path, err=format_exception(e)))

    if moved > 0:
        print(_t(
            "model_tmp_cache_flushed").format(count=moved))

    if final:
        tmp_dir = cfg.get('_tmp_model_dir')
        if tmp_dir and os.path.isdir(tmp_dir):
            try:
                os.rmdir(tmp_dir)
            except OSError:
                pass

    return moved

# Save a torch state_dict, using Linux tmp model cache when enabled.
def _save_state_dict_with_optional_tmp(cfg, state_dict, final_path):
    _init_linux_tmp_model_cache(cfg)

    if cfg.get('_tmp_model_dir'):
        tmp_path = _tmp_model_path_for(cfg, final_path)
        os.makedirs(os.path.dirname(os.path.abspath(tmp_path)) or '.', exist_ok=True)
        torch.save(state_dict, tmp_path)
        _record_tmp_model_file(cfg, tmp_path, final_path)
        return tmp_path

    os.makedirs(os.path.dirname(os.path.abspath(final_path)) or '.', exist_ok=True)
    torch.save(state_dict, final_path)
    return final_path

# Save a pickle file, using Linux tmp model cache when enabled.

# Remove one process weight from disk and from any pending model cache.
def _discard_process_checkpoint(cfg, path):
    final_path = os.path.abspath(path)
    if cfg.get('_tmp_model_dir'):
        cached = _tmp_model_path_for(cfg, final_path)
        Path(cached).unlink(missing_ok=True)
        cfg.get('_tmp_model_pending', {}).pop(os.path.abspath(cached), None)
    Path(final_path).unlink(missing_ok=True)

# Save a model state_dict checkpoint for later umap_cli.py restoration.
def _save_process_checkpoint(cfg, model, epoch):
    ckpt_dir = cfg.get('processCheckpointDir') or os.path.join(cfg.get('outputDir', DEFAULT_OUTPUT_DIR), 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)

    checkpoint_epoch = int(epoch) + int(cfg.get('checkpointEpochBase', 0) or 0)
    save_path = os.path.join(ckpt_dir, f"epoch_{checkpoint_epoch:04d}.pt")
    actual_path = _save_state_dict_with_optional_tmp(cfg, model.state_dict(), save_path)
    keep = int(cfg.get('keepLastProcessCheckpoints', 0) or 0)
    if keep > 0:
        from common.training.checkpoints import ProcessCheckpointRetention
        retention = cfg.get('_process_checkpoint_retention')
        directory = Path(ckpt_dir).resolve()
        if retention is None or retention.directory != directory:
            retention = ProcessCheckpointRetention(directory, 'epoch_')
            cfg['_process_checkpoint_retention'] = retention
        retention.record(Path(save_path), checkpoint_epoch, keep,
                         lambda path: _discard_process_checkpoint(cfg, path))

    print(
        _t(
            "msg_process_checkpoint_saved").format(path=save_path)
    )

    if actual_path != save_path:
        print(
            _t(
                "msg_process_checkpoint_cached").format(path=actual_path)
        )

def _save_initial_state(cfg, model):
    """Save the fully initialized model before any training update."""
    if not cfg.get('saveInitialState', False):
        return None
    ckpt_dir = cfg.get('processCheckpointDir') or os.path.join(cfg.get('outputDir', DEFAULT_OUTPUT_DIR), 'checkpoints')
    save_path = os.path.join(ckpt_dir, 'epoch_init.pt')
    actual_path = _save_state_dict_with_optional_tmp(cfg, model.state_dict(), save_path)
    print(_t('msg_process_checkpoint_saved').format(path=save_path))
    if actual_path != save_path:
        print(_t('msg_process_checkpoint_cached').format(path=actual_path))
    return actual_path


# Configure visualization after training/data parameters are known.
def _configure_visualization(cfg, trDS, num_cls, class_names, out_dir):

    set_visual_language(get_language(), TRANS_MAP)
    set_umap_language(get_language(), TRANS_MAP)

    # CLI mode: explicit flag controls whether visualization is enabled.
    # Interactive mode: when the key is absent, ask once after training params are complete.
    if 'enableVisualization' not in cfg and sys.stdin.isatty():
        ans = input("\n" + _t("prompt_enable_visualization")).strip().lower()
        cfg['enableVisualization'] = ans in ['y', 'yes', '1', 'true']

    if not cfg.get('enableVisualization', False):
        cfg['visualConfig'] = {'enable_visualization': False}
        cfg['enableVisualization'] = False
        _configure_no_visual_checkpoints(cfg, out_dir)
        return cfg['visualConfig']

    template = cfg.get('visTemplate', 'default') or 'default'
    user_cfg = {}

    overrides = cli_overrides_from_args(cfg)

    visual_cfg = build_visual_config(
        template=template,
        dataset=trDS,
        num_classes=num_cls,
        class_names=class_names,
        user_config=user_cfg,
        overrides=overrides,
    )

    visual_cfg['enable_visualization'] = True


    # Apply editable visualization settings without simulated output.
    if sys.stdin.isatty() and not cfg.get('_visual_from_cli', False):
        visual_cfg = interactive_configure(visual_cfg)


    visual_cfg = _configure_landmark_trajectory_after_umap_config(cfg, visual_cfg)

    # Save the resolved visualization configuration when requested.
    if visual_cfg.get('enable_visualization') and cfg.get('saveVisConfig'):
        save_visual_config(visual_cfg, cfg['saveVisConfig'])
        print(_t('matrix_training_visual_config_saved').format(path=cfg['saveVisConfig']))


    cfg['visualConfig'] = visual_cfg
    cfg['enableVisualization'] = bool(visual_cfg.get('enable_visualization', False))

    if not cfg['enableVisualization']:
        _configure_no_visual_checkpoints(cfg, out_dir)

    return visual_cfg

# Build parameter dictionary for model initialization from config and dataset.
def _build_para_dict(cfg, trDS, num_cls):
    return {
        'feaLen': trDS.x.shape[1],
        'numCls': num_cls,
        'discreteNumList': cfg.get('discreteNumList', []),
        'numLM': cfg['numLM'],
        'lm_chunk_size':   cfg.get('lmChunkSize', 128),
        'checkpoint_chunks': bool(cfg.get('checkpointChunks', True)),
        'discreteMask': cfg.get('discreteMask', []),
        'continueMask': None,
        'updateMu': bool(cfg['updateMu']),
        'updateStd': bool(cfg['updateStd']),
        'offload_device': cfg.get('offloadDevice', 'cpu'),
        'expand_on': cfg.get('expandOn', 'compute'),
        'pin_offload': bool(cfg.get('pinOffload', True)),
        'w_per_feature': bool(cfg.get('wPerFeature', True)),
        'vote_per_comb': bool(cfg.get('votePerComb', True)),

        # repo.py: unified distance/similarity scoring kernel.
        # Built-ins: rbf, euclidean/l2, cosine/cos, poly/polynomial.
        # Custom is restored from file metadata; do NOT pickle the function object.
        'kernel': canonical_kernel_name(cfg.get('kernel', 'rbf')),
        'kernel_kwargs': cfg.get('kernel_kwargs', parse_kernel_kwargs_cfg(cfg.get('kernelKwargs', {}))),
        'custom_kernel_file': cfg.get('customKernelFile', cfg.get('custom_kernel_file', '')),
        'custom_kernel_func': cfg.get('customKernelFunc', cfg.get('custom_kernel_func', 'custom_kernel')),

        'elastic_global_lam': cfg.get('lam', 0.0),
        'elastic_global_alpha': cfg.get('alpha', 0.5),
        'elastic_pos_lam': cfg.get('elasticPos', [None, None])[0] if cfg.get('elasticPos') else None,
        'elastic_pos_alpha': cfg.get('elasticPos', [None, None])[1] if cfg.get('elasticPos') else None,
        'elastic_w_lam': cfg.get('elasticW', [None, None])[0] if cfg.get('elasticW') else None,
        'elastic_w_alpha': cfg.get('elasticW', [None, None])[1] if cfg.get('elasticW') else None,
        'elastic_vote_lam': cfg.get('elasticVote', [None, None])[0] if cfg.get('elasticVote') else None,
        'elastic_vote_alpha': cfg.get('elasticVote', [None, None])[1] if cfg.get('elasticVote') else None,
    }

# Save model initialization and complete task settings in one PT artifact.
def _save_para_dict(cfg, paraDict):
    metadata = ({'label_mapping': _json_value(cfg['_matrix_label_mapping'])}
                if '_matrix_label_mapping' in cfg else None)
    save_model_parameters(cfg['paraDictSavePath'], _saved_config(cfg),
                          _json_value(paraDict), engine='matrix', evaluation_metadata=metadata)

# Estimate GPU memory usage and prompt user if exceeding limit.
def _estimate_memory_and_confirm(cfg, trDS, num_cls, paraDict):
    discrete_num_list = cfg.get('discreteNumList', [])
    num_lm = cfg.get('numLM', 1024)
    dtype_str = cfg.get('dtype', 'float32')

    n_dis = len(discrete_num_list)
    fea_len = trDS.x.shape[1] if hasattr(trDS, 'x') else trDS[0][0].shape[0]
    n_con = fea_len - n_dis

    try:
        n_comb = 1
        for dim in discrete_num_list:
            n_comb *= int(dim)
            if n_comb > 10 ** 10:
                raise OverflowError(_t('terminal_combination_space_too_large_8b3ea1fd'))
    except OverflowError:
        n_comb = float('inf')

    bytes_per_elem = 4 if dtype_str == 'float32' else 2
    size_pos = n_comb * num_cls * num_lm * n_con * bytes_per_elem if n_comb != float('inf') else float('inf')
    w_dim_factor = n_con if paraDict['w_per_feature'] else 1
    size_w = n_comb * num_cls * num_lm * w_dim_factor * bytes_per_elem if n_comb != float('inf') else float('inf')

    if paraDict['vote_per_comb']:
        size_vote = n_comb * num_cls * num_lm * bytes_per_elem if n_comb != float('inf') else float('inf')
    else:
        size_vote = num_cls * num_lm * 4

    total_memory_bytes = size_pos + size_w + size_vote
    total_memory_gb = total_memory_bytes / (1024 ** 3)
    MEMORY_LIMIT_GB = 12.0

    if total_memory_gb > MEMORY_LIMIT_GB or n_comb == float('inf'):
        print("\n" + "!" * 60)
        print(_t("warn_oom_risk"))
        print(_t("msg_mem_est").format(total_memory_gb))
        n_comb_str = n_comb if n_comb != float('inf') else _t("word_infinity")
        print(_t("msg_oom_source").format(n_comb_str))
        print(_t("msg_discrete_dims").format(discrete_num_list))
        print(_t("msg_model_params").format(n_con, num_cls, num_lm))
        print("!" * 60)

        while True:
            choice = input(_t("prompt_oom_continue")).strip().lower()
            if choice == 'y':
                print(_t("msg_force_continue"))
                break
            elif choice == 'n':
                print(_t("msg_train_cancelled"))
                sys.exit(0)
            else:
                print(_t("err_invalid_yn"))
    else:
        print(_t("msg_mem_check_pass").format(total_memory_gb))

    return n_con

# Create data loaders for training and validation datasets.
def _build_data_loaders(cfg, trDS, vaDS):
    trDL = torch.utils.data.DataLoader(trDS, batch_size=cfg['batchSize'], shuffle=True, num_workers=0)
    vaDL = torch.utils.data.DataLoader(vaDS, batch_size=cfg['batchSize'], shuffle=False, num_workers=0)
    trDL_vis = torch.utils.data.DataLoader(trDS, batch_size=cfg['batchSize'], shuffle=False, num_workers=0)
    vaDL_vis = torch.utils.data.DataLoader(vaDS, batch_size=cfg['batchSize'], shuffle=False, num_workers=0)
    return trDL, vaDL, trDL_vis, vaDL_vis

# Initialize model based on mode (sparse or dense) with given parameters.
def _initialize_model(cfg, paraDict, num_cls, n_con, model_mode):
    kernel = canonical_kernel_name(paraDict.get('kernel', cfg.get('kernel', 'rbf')))
    custom_kernel = cfg.get('custom_kernel', None)
    if kernel == 'custom':
        if custom_kernel is None:
            # This also supports restore-like calls where only paraDict metadata is available.
            cfg.setdefault('customKernelFile', paraDict.get('custom_kernel_file', ''))
            cfg.setdefault('customKernelFunc', paraDict.get('custom_kernel_func', 'custom_kernel'))
            custom_kernel = resolve_custom_kernel_config(cfg, load_callable=True, run_shape_check=False)
        validate_custom_kernel_output(
            custom_kernel,
            paraDict.get('kernel_kwargs', cfg.get('kernel_kwargs', {})),
            n_con=n_con,
            num_cls=num_cls,
        )

    if model_mode == 'sparse':
        print(_t("msg_init_sparse_model"))
        model_kwargs = dict(paraDict)
        model_kwargs.pop('custom_kernel_file', None)
        model_kwargs.pop('custom_kernel_func', None)
        model_kwargs['custom_kernel'] = custom_kernel
        model = repo.ClsModelLandMarkSparseOffload(
            **model_kwargs
        )
    else:
        print(_t("msg_init_dense_model"))
        model = repo.ClsModelLandMarkDense(
            feaLen=paraDict['feaLen'],
            numCls=num_cls,
            discreteNumList=cfg.get('discreteNumList', []),
            numLM=cfg.get('numLM'),
            discreteMask=paraDict.get('discreteMask'),
            continueMask=paraDict.get('continueMask'),
            w_per_feature=paraDict.get('w_per_feature', cfg.get('wPerFeature', cfg.get('w_per_feature', True))),
            vote_per_comb=paraDict.get('vote_per_comb', cfg.get('votePerComb', cfg.get('vote_per_comb', True))),
            kernel=canonical_kernel_name(paraDict.get('kernel', cfg.get('kernel', 'rbf'))),
            kernel_kwargs=paraDict.get('kernel_kwargs', cfg.get('kernel_kwargs', parse_kernel_kwargs_cfg(cfg.get('kernelKwargs', {})))),
            custom_kernel=custom_kernel,
            elastic_global_lam=paraDict.get('elastic_global_lam', 0.0),
            elastic_global_alpha=paraDict.get('elastic_global_alpha', 0.5),
            elastic_pos_lam=paraDict.get('elastic_pos_lam'),
            elastic_pos_alpha=paraDict.get('elastic_pos_alpha'),
            elastic_w_lam=paraDict.get('elastic_w_lam'),
            elastic_w_alpha=paraDict.get('elastic_w_alpha'),
            elastic_vote_lam=paraDict.get('elastic_vote_lam'),
            elastic_vote_alpha=paraDict.get('elastic_vote_alpha')
        )
        for name, param in model.named_parameters():
            if name in ("mu", "std"):
                continue
            param.requires_grad = True
    return model

# Apply or disable Z-score normalization consistently.
def _apply_zscore_if_needed(cfg, model, trDS):
    if cfg.get('zScoreNorm', False):
        trData = torch.stack([trDS[i][0] for i in range(len(trDS))])
        model.normByTrainData(trData)

        if hasattr(model, "mu"):
            model.mu.requires_grad_(bool(cfg.get("updateMu", True)))
        if hasattr(model, "std"):
            model.std.requires_grad_(bool(cfg.get("updateStd", False)))

        print(_t("msg_zscore_applied"))
        return

    with torch.no_grad():
        if hasattr(model, "mu"):
            model.mu.data.zero_()
        if hasattr(model, "std"):
            model.std.data.fill_(1.0)

    if hasattr(model, "mu"):
        model.mu.requires_grad_(False)
    if hasattr(model, "std"):
        model.std.requires_grad_(False)

    print(_t("msg_zscore_disabled_identity"))

# Initialize landmarks uniformly inside the training sample feature range when Z-score is disabled.
@torch.no_grad()
def _init_landmarks_by_sample_range_when_no_zscore(cfg, model, trDS):
    if cfg.get("zScoreNorm", False):
        return

    if not hasattr(model, "pos_weight"):
        return

    if not hasattr(trDS, "x"):
        print(_t("msg_landmark_init_no_x"))
        return

    x_all = torch.as_tensor(trDS.x).float()

    if hasattr(model, "continue_idx"):
        cont_idx = model.continue_idx.detach().cpu().long()
        x_cont = x_all.index_select(1, cont_idx)
    else:
        x_cont = x_all

    # Replace non-finite range values before landmark initialization.
    finite_mask = torch.isfinite(x_cont)
    if not finite_mask.all():
        x_cont = x_cont.clone()
        col_mean = torch.nanmean(torch.where(finite_mask, x_cont, torch.nan), dim=0)
        col_mean = torch.where(torch.isfinite(col_mean), col_mean, torch.zeros_like(col_mean))
        x_cont[~finite_mask] = col_mean.repeat(x_cont.size(0), 1)[~finite_mask]

    feat_min = x_cont.min(dim=0).values
    feat_max = x_cont.max(dim=0).values

    # Keep constant feature dimensions from producing a zero range.
    span = (feat_max - feat_min).clamp_min(1e-6)

    n_comb = int(getattr(model, "nComb", 1))
    num_cls = int(model.numCls)
    num_lm = int(model.numLM)
    n_con = int(model.nCon)

    total_lm = n_comb * num_cls * num_lm

    # Initialize each landmark dimension within its sample-derived range.
    rand_unit = torch.rand(total_lm, n_con)
    sampled = feat_min.unsqueeze(0) + rand_unit * span.unsqueeze(0)

    pos_new = sampled.reshape(n_comb, num_cls, num_lm, n_con)

    # Support both dense [nComb, C, L, nCon] and sparse flattened layouts.
    if model.pos_weight.ndim == 4:
        pos_write = pos_new
    elif model.pos_weight.ndim == 2:
        pos_write = pos_new.reshape(n_comb, num_cls * num_lm * n_con)
    else:
        raise ValueError(_t("err_unexpected_pos_weight_shape").format(shape=tuple(model.pos_weight.shape)))

    pos_write = pos_write.to(
        device=model.pos_weight.device,
        dtype=model.pos_weight.dtype,
    )

    model.pos_weight.data.copy_(pos_write)

    print(
        _t("msg_landmark_init_range_done").format(
            nComb=n_comb,
            numCls=num_cls,
            numLM=num_lm,
            nCon=n_con,
        )
    )

# Initialize UMAP visualizer and precompute initial embeddings.
def _prepare_umap_visualizer(cfg, trDS, trDL_vis, vaDL_vis, model, dtype, num_cls, out_dir, class_names, model_mode,
                             ):
    visual_cfg = cfg.get('visualConfig', {}) or {}

    if not visual_cfg.get('enable_visualization', False):
        return None

    from common.output_paths import VISUALIZATION_OUTPUTS, default_stage_output, resolve_output_directory
    vis_dir = str(resolve_output_directory(
        default_stage_output(out_dir, 'visualization_export'),
        VISUALIZATION_OUTPUTS, stage='visualize', clear=True))
    os.makedirs(vis_dir, exist_ok=True)

    visual_cfg.setdefault('use_linux_tmp_frames', False)
    visual_cfg.setdefault('tmp_flush_free_ratio', 0.15)
    visual_cfg.setdefault('tmp_flush_min_free_gb', 1.0)
    # Protect against unexpected shutdowns by periodically moving cached
    # frames from /dev/shm back to the original disk frame directory.
    # Set to 0 in visual overrides to disable periodic flushing.
    visual_cfg.setdefault('tmp_flush_every_n_frames', 20)

    visualizer = LandmarkUMAPVisualizer(
        num_classes=num_cls,
        output_dir=vis_dir,
        class_names=visual_cfg.get('class_name_map', class_names),
        model_mode=model_mode,
        apply_log1p=getattr(trDS, 'applyLog1p', False),
        apply_zscore=cfg.get('zScoreNorm', False),
        visual_config=visual_cfg,
    )

    print(_t(
        "umap_msg_prepare_initial"), flush=True)
    visualizer.precompute_sample_umap(model, trDL_vis, vaDL_vis, _execution_device(cfg), dtype,)
    print(_t("umap_msg_draw_initial"), flush=True)
    visualizer.draw_epoch0()
    print(_t("umap_msg_initial_done"), flush=True)

    return visualizer

# Compile the dense CUDA route and retain eager execution on other devices.
def _compile_dense_model_if_needed(model, model_mode, device):
    if model_mode == 'dense':
        if torch.device(device).type != 'cuda':
            print(_t('matrix_compile_non_cuda_eager').format(device=device), flush=True)
            return model
        try:
            print(_t("msg_compile_dense_start"))
            model = torch.compile(model)
            print(_t("msg_compile_dense_ready"))
        except Exception as e:
            print(_t("warn_compile_failed").format(format_exception(e)))
    return model

# Parse learning rate configuration string into dictionary format.
def parse_lr_cfg(val, default_lr):
    if isinstance(val, dict): return val
    if isinstance(val, (float, int)): return {"lr": float(val)}
    if isinstance(val, str):
        try:
            return {"lr": float(val)}
        except ValueError:
            try:
                return eval(f"dict({val})")
            except Exception as e:
                print(_t("warn_optimizer_param_parse").format(val, default_lr, format_exception(e)))
                return {"lr": default_lr}
    return {"lr": default_lr}

# Synchronize optimizer configuration between sparse and dense modes.
def _sync_optimizer_cfg(cfg):
    if cfg.get('modelMode', 'dense') == 'dense':
        cfg['sparseOpt'] = cfg.get('denseOpt', 'AdamW')
        cfg['sparseLR'] = cfg.get('denseLR', "lr=0.001")
    elif cfg.get('modelMode', 'dense') == 'sparse':
        if 'denseOpt' not in cfg: cfg['denseOpt'] = 'AdamW'
        if 'denseLR' not in cfg: cfg['denseLR'] = "lr=0.001"

# Build parameter groups for sparse optimizer with custom or global learning rates.
def _build_sparse_param_groups(cfg, model, paraDict):
    sparse_params_groups = []
    if cfg.get('optMode', 'global') == 'custom':
        pos_dict = parse_lr_cfg(cfg.get('sparsePosLR', "lr=0.01"), 0.01)
        w_dict = parse_lr_cfg(cfg.get('sparseWLR', "lr=0.01"), 0.01)
        vote_dict = parse_lr_cfg(cfg.get('sparseVoteLR', "lr=0.01"), 0.01)

        for n, p in model.named_parameters():
            name = n.split('.')[-1]
            if name == "pos_weight":
                sparse_params_groups.append({'params': p, **pos_dict})
            elif name == "w_weight":
                sparse_params_groups.append({'params': p, **w_dict})
            elif name == "vote_weight" and paraDict['vote_per_comb']:
                sparse_params_groups.append({'params': p, **vote_dict})
    else:
        s_dict = parse_lr_cfg(cfg.get('sparseLR', "lr=0.01"), 0.01)
        if paraDict['vote_per_comb']:
            sparse_params_list = [p for n,p in model.named_parameters()
                        if n.split('.')[-1] in ("pos_weight","w_weight","vote_weight")]
        else:
            sparse_params_list = [p for n,p in model.named_parameters()
                        if n.split('.')[-1] in ("pos_weight","w_weight")]
        sparse_params_groups = [{'params': sparse_params_list, **s_dict}]
    return sparse_params_groups

# Extract dense model parameters excluding sparse-specific weights.
def _build_dense_params(model, paraDict):
    if paraDict['vote_per_comb']:
        dense_params = [p for n,p in model.named_parameters()
                    if n.split('.')[-1] not in ("pos_weight","w_weight","vote_weight")]
    else:
        dense_params = [p for n,p in model.named_parameters()
                    if n.split('.')[-1] not in ("pos_weight","w_weight")]
    return dense_params

# Keep sparse table gradients compatible with the selected optimizer.
def _requires_dense_sparse_optimizer(cfg, model_mode):
    lam_val = cfg.get('lam', 0.0)
    lam_pos = cfg.get('elasticPos', [0.0, 0.0])[0] if cfg.get('elasticPos') else 0.0
    lam_w = cfg.get('elasticW', [0.0, 0.0])[0] if cfg.get('elasticW') else 0.0
    lam_vote = cfg.get('elasticVote', [0.0, 0.0])[0] if cfg.get('elasticVote') else 0.0
    is_dense = (model_mode == 'dense')
    has_reg = (lam_val > 0) or (lam_pos > 0) or (lam_w > 0) or (lam_vote > 0)
    # Hit-only regularization uses the same sparse embedding lookups as the
    # prediction loss. It does not turn sparse table gradients into dense ones.
    force_adam = is_dense
    return has_reg, force_adam

# Initialize sparse optimizer based on configuration and regularization requirements.
def _init_sparse_optimizer(cfg, sparse_params_groups, paraDict, model_mode):
    so_name = cfg.get('sparseOpt', 'SparseAdam')
    has_reg, force_adam = _requires_dense_sparse_optimizer(cfg, model_mode)

    if so_name == 'SparseAdam':
        if force_adam:
            reason = _t("word_regularization_detected") if has_reg else _t("word_dense_mode")
            print(_t("msg_sparseadam_to_adam").format(reason))
            opt_s = torch.optim.Adam(sparse_params_groups)
        else:
            opt_s = torch.optim.SparseAdam(sparse_params_groups)
    elif so_name == 'Adagrad':
        opt_s = torch.optim.Adagrad(sparse_params_groups)
    elif so_name == 'SGD':
        opt_s = torch.optim.SGD(sparse_params_groups)
    elif so_name == 'Adam':
        opt_s = torch.optim.Adam(sparse_params_groups)
    elif so_name == 'AdamW':
        opt_s = torch.optim.AdamW(sparse_params_groups)
    elif so_name == 'RMSprop':
        opt_s = torch.optim.RMSprop(sparse_params_groups)
    else:
        if force_adam:
            opt_s = torch.optim.Adam(sparse_params_groups)
        else:
            opt_s = torch.optim.SparseAdam(sparse_params_groups)

    if cfg.get('compile', False) and isinstance(opt_s, torch.optim.SparseAdam):
        print(_t("warn_sparseadam_compile"))

    return opt_s

# Initialize dense optimizer based on configuration settings.
def _init_dense_optimizer(cfg, dense_params):
    d_dict = parse_lr_cfg(cfg.get('denseLR', "lr=0.001"), 0.001)
    do_name = cfg.get('denseOpt', 'AdamW')
    if do_name == 'Adam':
        opt_d = torch.optim.Adam(dense_params, **d_dict)
    elif do_name == 'SGD':
        opt_d = torch.optim.SGD(dense_params, **d_dict)
    elif do_name == 'RMSprop':
        opt_d = torch.optim.RMSprop(dense_params, **d_dict)
    else:
        opt_d = torch.optim.AdamW(dense_params, **d_dict)
    return opt_d

# ==========================
# Matrix kernel adaptation and validation
# ==========================
KERNEL_ALIASES = {
    "rbf": "rbf",
    "rbf_like": "rbf",
    "rbf-like": "rbf",
    "euclidean": "euclidean",
    "l2": "euclidean",
    "cosine": "cosine",
    "cos": "cosine",
    "poly": "poly",
    "polynomial": "poly",
    "custom": "custom",
}

KERNEL_KWARGS_SCHEMA = {
    "rbf": {
        "allowed": {"z_cap"},
        "defaults": "z_cap=None",
        "example": "z_cap=5.0",
        "desc": "RBF supports: z_cap. Defaults: z_cap=None. Example: z_cap=5.0",
    },
    "euclidean": {
        "allowed": {"z_cap", "eps"},
        "defaults": "z_cap=None, eps=1e-8",
        "example": "z_cap=5.0,eps=1e-8",
        "desc": "Euclidean/L2 supports: z_cap, eps. Defaults: z_cap=None, eps=1e-8. Example: z_cap=5.0,eps=1e-8",
    },
    "cosine": {
        "allowed": {"eps"},
        "defaults": "eps=1e-8",
        "example": "eps=1e-8",
        "desc": "Cosine supports: eps. Defaults: eps=1e-8. Example: eps=1e-8",
    },
    "poly": {
        "allowed": {"eps", "degree", "gamma", "coef0"},
        "defaults": "degree=2, gamma=1.0, coef0=0.0, eps=1e-8",
        "example": "degree=2,gamma=1.0,coef0=0.0,eps=1e-8",
        "desc": "Polynomial supports: degree, gamma, coef0, eps. Defaults: degree=2, gamma=1.0, coef0=0.0, eps=1e-8. Example: degree=2,gamma=1.0,coef0=0.0,eps=1e-8",
    },
    # custom accepts arbitrary kwargs, but a user-supplied Python function must
    # be loaded from --customKernelFile / --customKernelFunc.
    "custom": {
        "allowed": None,
        "defaults": "defined by your custom_kernel function; empty input passes no kwargs",
        "example": "scale=1.0,temperature=1.0",
        "desc": "Custom accepts kwargs required by your custom_kernel(...). Defaults are defined by that function. You must also provide --customKernelFile and --customKernelFunc.",
    },
}

def canonical_kernel_name(kernel):
    key = str(kernel or "rbf").strip().lower()
    if key not in KERNEL_ALIASES:
        supported = ", ".join(sorted(KERNEL_ALIASES))
        raise ValueError(_t('matrix_training_unsupported_kernel').format(kernel=repr(kernel), supported=supported))
    return KERNEL_ALIASES[key]

def kernel_kwargs_example(kernel):
    kernel = canonical_kernel_name(kernel)
    return KERNEL_KWARGS_SCHEMA[kernel]["example"]

def kernel_kwargs_help(kernel):
    kernel = canonical_kernel_name(kernel)
    schema = KERNEL_KWARGS_SCHEMA[kernel]
    allowed = schema["allowed"]
    if allowed is None:
        allowed_text = _t("kernel_kwargs_allowed_custom")
    elif len(allowed) == 0:
        allowed_text = _t("kernel_kwargs_allowed_none")
    else:
        allowed_text = ", ".join(sorted(allowed))

    return (
        _t(
            "kernel_kwargs_help_line").format(kernel=kernel, allowed=allowed_text)
        + "\n  "
        + _t(
            "kernel_kwargs_default_line").format(defaults=(_t("kernel_kwargs_custom_defaults") if get_language() == "cn" and kernel == "custom" else schema.get("defaults", "")))
        + "\n  "
        + _t(
            "kernel_kwargs_example_line").format(example=schema["example"])
        + "\n  "
        + _t(
            "kernel_kwargs_comma_hint")
        + "\n  "
        + _t(
            "kernel_kwargs_empty_hint")
    )

# Split `a=1,b={'x':2}` by top-level commas only.
def _split_top_level_commas(text):
    
    parts = []
    start = 0
    depth = 0
    quote = None
    escape = False
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = set(pairs.values())

    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in {"'", '"'}:
            quote = ch
            continue
        if ch in pairs:
            depth += 1
            continue
        if ch in closing:
            depth = max(0, depth - 1)
            continue
        if ch == "," and depth == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    last = text[start:].strip()
    if last:
        parts.append(last)
    return parts

def _parse_literal_value(text):
    text = str(text).strip()
    if text == "":
        return ""
    lowered = text.lower()
    if lowered in {"none", "null"}:
        return None
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return ast.literal_eval(text)
    except Exception:
        # Allow bare strings only when explicitly needed; matrix kernel keyword arguments
        # are currently numeric/None, so this mostly improves the error context.
        return text

# Parse kernel kwargs from CLI/config into a dict.
# 
#     Accepted forms:
#       1) empty string -> {}
#       2) comma-separated key=value -> eps=1e-8,degree=2
# 
#     JSON/Python dict strings are intentionally NOT accepted in the outer CLI
#     because this tool uses a beginner-friendly comma format only.
def parse_kernel_kwargs_cfg(value):
    
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        # Internal/programmatic config may already hold a parsed dict.
        # User-facing CLI input should still use comma-separated key=value.
        return dict(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return {}

        if text.startswith("{") or text.endswith("}"):
            raise ValueError(
                _t(
                    "err_kernel_kwargs_json_not_supported")
            )

        out = {}
        for part in _split_top_level_commas(text):
            if "=" not in part:
                raise ValueError(
                    _t(
                        "err_kernel_kwargs_format").format(item=part)
                )
            k, v = part.split("=", 1)
            k = k.strip()
            if not k:
                raise ValueError(
                    _t(
                        "err_kernel_kwargs_empty_key").format(item=part)
                )
            out[k] = _parse_literal_value(v)
        return out
    raise TypeError(
        _t(
            "err_kernel_kwargs_type").format(type_name=type(value).__name__)
    )

def _ensure_numeric_kernel_kwarg(kwargs, key, *, positive=False, integer=False, allow_none=False):
    if key not in kwargs:
        return
    value = kwargs[key]
    if value is None and allow_none:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(_t('matrix_training_kernel_kwarg_numeric').format(key=key, value=repr(value)))
    if positive and float(value) <= 0:
        raise ValueError(_t('matrix_training_kernel_kwarg_positive').format(key=key, value=repr(value)))
    if integer:
        if int(value) != value:
            raise ValueError(_t('matrix_training_kernel_kwarg_integer').format(key=key, value=repr(value)))
        kwargs[key] = int(value)
    else:
        kwargs[key] = float(value)


def _clean_optional_path(value):
    text = str(value or "").strip().strip("'\"")
    if text.lower() in {"", "none", "null"}:
        return ""
    return text

def _module_name_for_custom_kernel(file_path):
    abs_path = os.path.abspath(file_path)
    digest = hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:12]
    base = os.path.splitext(os.path.basename(abs_path))[0]
    safe_base = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in base)
    return f"_lm_custom_kernel_{safe_base}_{digest}"

# Load a custom kernel function from a .py file.
# 
#     The user function must have signature compatible with:
#         fn(x_continue, pos_chunk, w_chunk, **kernel_kwargs) -> score
#     where score has shape [B, C, chunkL].
def load_custom_kernel_from_file(file_path, func_name):
    
    file_path = _clean_optional_path(file_path)
    func_name = str(func_name or "").strip()

    if not file_path:
        raise ValueError(_t(
            "err_custom_kernel_file_required"))
    if not func_name:
        raise ValueError(_t(
            "err_custom_kernel_func_required"))
    if not os.path.isfile(file_path):
        raise FileNotFoundError(_t(
            "err_custom_kernel_file_not_found").format(path=file_path))
    if not file_path.lower().endswith(".py"):
        raise ValueError(_t(
            "err_custom_kernel_file_ext").format(path=file_path))

    module_name = _module_name_for_custom_kernel(file_path)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(_t(
            "err_custom_kernel_import_failed").format(path=file_path))

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    fn = getattr(module, func_name, None)
    if fn is None:
        raise AttributeError(_t(
            "err_custom_kernel_func_not_found").format(func=func_name, path=file_path))
    if not callable(fn):
        raise TypeError(_t(
            "err_custom_kernel_not_callable").format(func=func_name))
    return fn

# Run a small shape check before training/restore uses a custom kernel.
def validate_custom_kernel_output(custom_kernel, kernel_kwargs, *, n_con=4, num_cls=2, chunk_l=3, device="cpu"):
    if custom_kernel is None:
        raise ValueError(_t(
            "err_custom_kernel_missing_callable"))

    dtype = torch.float32
    x_continue = torch.randn(2, int(n_con), dtype=dtype, device=device)
    pos_chunk = torch.randn(2, int(num_cls), int(chunk_l), int(n_con), dtype=dtype, device=device)
    w_chunk = torch.ones(2, int(num_cls), int(chunk_l), int(n_con), dtype=dtype, device=device)

    with torch.no_grad():
        score = custom_kernel(x_continue, pos_chunk, w_chunk, **({} if kernel_kwargs is None else dict(kernel_kwargs)))

    expected = (2, int(num_cls), int(chunk_l))
    if not torch.is_tensor(score):
        raise TypeError(_t(
            "err_custom_kernel_return_tensor").format(type_name=type(score).__name__))
    if tuple(score.shape) != expected:
        raise ValueError(_t(
            "err_custom_kernel_return_shape").format(shape=tuple(score.shape), expected=expected))
    if not torch.isfinite(score).all().item():
        raise ValueError(_t(
            "err_custom_kernel_non_finite"))
    return True

# Load/validate custom kernel metadata when cfg['kernel'] == 'custom'.
def resolve_custom_kernel_config(cfg, *, load_callable=True, run_shape_check=False, n_con=4, num_cls=2):
    kernel = canonical_kernel_name(cfg.get("kernel", "rbf"))
    if kernel != "custom":
        cfg["custom_kernel"] = None
        return None

    custom_file = _clean_optional_path(cfg.get("customKernelFile", cfg.get("custom_kernel_file", "")))
    custom_func = str(cfg.get("customKernelFunc", cfg.get("custom_kernel_func", "custom_kernel")) or "").strip()
    if not custom_func:
        custom_func = "custom_kernel"

    if custom_file:
        custom_file = os.path.abspath(custom_file)

    cfg["customKernelFile"] = custom_file
    cfg["customKernelFunc"] = custom_func
    cfg["custom_kernel_file"] = custom_file
    cfg["custom_kernel_func"] = custom_func

    if load_callable:
        fn = load_custom_kernel_from_file(custom_file, custom_func)
        cfg["custom_kernel"] = fn
        if run_shape_check:
            validate_custom_kernel_output(fn, cfg.get("kernel_kwargs", {}), n_con=n_con, num_cls=num_cls)
        return fn

    return None

# Validate kwargs against the supported matrix kernel keyword arguments.
def validate_kernel_kwargs(kernel, kwargs, custom_kernel=None):
    kernel = canonical_kernel_name(kernel)
    kwargs = {} if kwargs is None else dict(kwargs)
    schema = KERNEL_KWARGS_SCHEMA[kernel]
    allowed = schema["allowed"]

    if kernel == "custom":
        if custom_kernel is None:
            raise ValueError(
                _t(
                    "err_custom_kernel_required_for_custom")
            )
        return kwargs

    unknown = set(kwargs) - set(allowed)
    if unknown:
        allowed_text = ", ".join(sorted(allowed)) if allowed else "no kwargs"
        raise ValueError(
            _t(
                "err_kernel_kwargs_unsupported").format(
                kernel=kernel,
                unknown=sorted(unknown),
                allowed=allowed_text,
                example=schema["example"],
            )
        )

    _ensure_numeric_kernel_kwarg(kwargs, "eps", positive=True)
    _ensure_numeric_kernel_kwarg(kwargs, "z_cap", positive=True, allow_none=True)
    _ensure_numeric_kernel_kwarg(kwargs, "degree", positive=True, integer=True)
    _ensure_numeric_kernel_kwarg(kwargs, "gamma")
    _ensure_numeric_kernel_kwarg(kwargs, "coef0")
    return kwargs

# Canonicalize cfg['kernel'] and validate cfg['kernelKwargs'] strictly.
def normalize_kernel_config(cfg):
    kernel = canonical_kernel_name(cfg.get("kernel", "rbf"))
    kwargs = parse_kernel_kwargs_cfg(cfg.get("kernel_kwargs", cfg.get("kernelKwargs", "")))
    cfg["kernel"] = kernel
    cfg["kernel_kwargs"] = kwargs

    # Load custom callable before kwargs validation, because custom requires it.
    if kernel == "custom":
        resolve_custom_kernel_config(cfg, load_callable=True, run_shape_check=False)
    else:
        cfg["custom_kernel"] = None

    kwargs = validate_kernel_kwargs(kernel, kwargs, custom_kernel=cfg.get("custom_kernel", None))

    cfg["kernel"] = kernel
    cfg["kernel_kwargs"] = kwargs
    cfg["kernelKwargs"] = format_kernel_kwargs_for_cli(kwargs)
    return kernel, kwargs

# Build both sparse and dense optimizers for the model.
def _build_optimizers(cfg, model, paraDict, model_mode):
    _sync_optimizer_cfg(cfg)
    sparse_params_groups = _build_sparse_param_groups(cfg, model, paraDict)
    dense_params = _build_dense_params(model, paraDict)
    opt_s = _init_sparse_optimizer(cfg, sparse_params_groups, paraDict, model_mode)
    opt_d = _init_dense_optimizer(cfg, dense_params)
    return opt_s, opt_d

# Execute one training epoch and return loss values.
def _train_one_epoch(model, trDL, dtype, cfg, opt_s, opt_d):
    totalLoss_ce, totalLoss_reg = 0, 0
    dataLen = 0
    model.train()

    gradAccumSteps = int(cfg.get('gradAccumSteps', 1) or 1)
    if gradAccumSteps < 1:
        gradAccumSteps = 1

    opt_s.zero_grad()
    opt_d.zero_grad()

    for step_idx, (x, y) in enumerate(trDL):
        device = _execution_device(cfg)
        x, y = x.to(dtype).to(device), y.to(device)
        dataLen += x.size(0)
        outputs = model(x, y, return_details=True)

        if isinstance(outputs, (tuple, list)):
            loss = outputs[0]
            details = outputs[2] if len(outputs) > 2 else {}
        else:
            loss = outputs
            details = {}

        if not loss.requires_grad:
            loss.requires_grad_(True)

        totalLoss_ce += details.get('loss_ce', loss).detach().cpu().item()
        totalLoss_reg += details.get('loss_reg', torch.tensor(0.0)).detach().cpu().item()

        # Gradient accumulation:
        # effective batch size = batchSize * gradAccumSteps.
        # Divide the loss to keep the update scale close to the original mini-batch mean update.
        (loss / gradAccumSteps).backward()

        is_accum_step = ((step_idx + 1) % gradAccumSteps == 0)
        is_last_step = ((step_idx + 1) == len(trDL))

        if is_accum_step or is_last_step:
            opt_s.step()
            opt_d.step()
            opt_s.zero_grad()
            opt_d.zero_grad()

    return totalLoss_ce, totalLoss_reg, dataLen

# Collect predictions and update UMAP visualization for current epoch.
def _draw_training_umap(visualizer, e, model, trDL_vis, vaDL_vis, dtype, cfg):
    if visualizer is None:
        return
    train_pred = collect_predictions(model, trDL_vis, dtype, _execution_device(cfg))
    val_pred = collect_predictions(model, vaDL_vis, dtype, _execution_device(cfg))
    visualizer.draw_epoch(e, model, train_pred, val_pred)

# ==========================
# Runtime Device Resolution
# ==========================
# Resolve the portable ``auto`` value once per operation while retaining the
# requested value in saved task configurations for cross-machine reuse.
def _xpu_is_available():
    return hasattr(torch, 'xpu') and torch.xpu.is_available()


def _seed_available_accelerators(seed):
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if _xpu_is_available():
        torch.xpu.manual_seed_all(seed)


def _resolve_execution_device(cfg):
    from common.execution_device import select_device
    requested = cfg.get('device', 'auto')
    device = select_device(requested)
    if str(requested).strip().lower() == 'auto':
        print(_t('matrix_device_auto_resolved').format(device=device), flush=True)
    cfg['_resolved_device'] = str(device)
    return cfg['_resolved_device']



def _execution_device(cfg):
    return str(cfg.get('_resolved_device') or _resolve_execution_device(cfg))


def _execution_dtype(cfg):
    requested = str(cfg.get('dtype', 'float32')).strip().lower()
    device = torch.device(_execution_device(cfg))
    if requested == 'float16' and str(cfg.get('device', 'auto')).lower() == 'auto' \
            and device.type not in {'cuda', 'xpu'}:
        if not cfg.get('_dtype_fallback_reported', False):
            print(_t('matrix_device_float16_fallback').format(device=device), flush=True)
            cfg['_dtype_fallback_reported'] = True
        return torch.float32
    return torch.float16 if requested == 'float16' else torch.float32

# ==========================
# Task configuration and evaluation
# ==========================
# bestStatDict.pt stores the best model weights. Optional process files
# contain intermediate model weights for later visualization.
def _atomic_json(path, payload):
    """Commit task metadata without exposing a partially written JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix='.' + path.name, suffix='.tmp', delete=False) as handle:
        temporary = handle.name
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items() if not callable(v)}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(_t('terminal_configuration_non_serializable').format(value_type=type(value).__name__))


def _saved_config(cfg):
    CONTROL_FIELDS = {'config', 'engine', 'overrides', 'help_topic', 'yes', 'lang'}
    excluded = {'custom_kernel', 'bestDictSavePath', 'paraDictSavePath', *CONTROL_FIELDS}
    saved = {k: _json_value(v) for k, v in cfg.items()
             if k not in excluded and not k.startswith('_') and not callable(v)}
    for key in ('trainFile', 'valFile', 'testFile', 'outputDir', 'discreteFile',
                'customKernelFile', 'processCheckpointDir'):
        if saved.get(key) and str(saved[key]).lower() != 'none':
            saved[key] = relative_path(saved[key])
    return normalize_paths(saved)


def _load_model_state_compatible(model, state):
    """Load either original or torch.compile-prefixed model parameters."""
    prefixed = any(key.startswith('_orig_mod.') for key in state)
    if hasattr(model, '_orig_mod'):
        if prefixed:
            model.load_state_dict(state, strict=True)
        else:
            model._orig_mod.load_state_dict(state, strict=True)
    elif prefixed:
        model.load_state_dict({key.removeprefix('_orig_mod.'): value
                               for key, value in state.items()}, strict=True)
    else:
        model.load_state_dict(state, strict=True)


# Run complete training loop with validation and visualization.
def _run_training_loop(cfg, model, trDL, vaDL, trDL_vis, vaDL_vis, dtype, visualizer, opt_s, opt_d,
                       ):
    bestValLoss = float('inf')
    bestEpoch = 0
    best_metrics = None
    start_epoch = 0

    vis_cfg = cfg.get('visualConfig', {}) or {}
    vis_interval = int(vis_cfg.get('vis_interval', 1))

    for e in range(start_epoch, cfg['epoches']):
        totalLoss_ce, totalLoss_reg, dataLen = _train_one_epoch(model, trDL, dtype, cfg, opt_s, opt_d,)

        metrics = validate(model, vaDL, dtype, _execution_device(cfg))

        if _should_save_process_checkpoint(cfg, e):
            _save_process_checkpoint(cfg, model, e)

        if visualizer is not None and vis_interval > 0:
            if e % vis_interval == 0 or e == cfg['epoches'] - 1:
                train_pred = collect_predictions(model, trDL_vis, dtype, _execution_device(cfg))
                val_pred = collect_predictions(model, vaDL_vis, dtype, _execution_device(cfg))
                visualizer.draw_epoch(e, model, train_pred, val_pred)

        totalLoss_ce /= dataLen
        totalLoss_reg /= dataLen
        totalLoss = totalLoss_ce + totalLoss_reg

        if metrics['loss_ce'] < bestValLoss:
            bestValLoss, bestEpoch = metrics['loss_ce'], e
            best_metrics = dict(metrics)
            _save_state_dict_with_optional_tmp(cfg, model.state_dict(), cfg['bestDictSavePath'])


        printTraining(e, opt_d, totalLoss, totalLoss_ce, totalLoss_reg, metrics, bestEpoch, bestValLoss,)

        if e - bestEpoch > cfg['earlyStopThres']:
            break
    enabled = bool(cfg.get('saveProcessCheckpoints', False)) or (
        not cfg.get('enableVisualization', False) and cfg.get('saveNoVisCheckpoints', False)
    )
    if enabled and 'e' in locals() and not _should_save_process_checkpoint(cfg, e):
        _save_process_checkpoint(cfg, model, e)
    return bestEpoch, best_metrics


def _print_matrix_evaluation(metrics, split, *, best_epoch=None, include_details=False):
    """Adapt native metric names for the shared console renderer only."""
    from common.training.runtime import print_evaluation_result
    print_evaluation_result(
        split=split, loss=metrics['loss_ce'],
        metrics={'accuracy': metrics['acc'], 'mcc': metrics['mcc'],
                 'regularization_loss': metrics['loss_reg']},
        selected_metrics=['accuracy', 'mcc'], best_epoch=best_epoch,
        include_details=include_details,
    )

# Prompt user for test file path after training if not provided.
def _resolve_test_file_after_training(cfg):
    test_file = cfg.get('testFile')
    if test_file is None and sys.stdin.isatty() and 'testFile' not in cfg:
        ans = input(_t("prompt_do_test")).strip().lower()
        if ans in ['y', 'yes', '']:
            tf = input(_t("prompt_test_file")).strip().strip("'\"")
            if os.path.exists(tf):
                test_file = tf
            else:
                print(_t("err_file_not_exist") + _t("msg_skip_test_suffix"))
        else:
            print(_t("msg_skip_test"))
    return test_file

# Evaluate model on test set and display results if test file available.
def _evaluate_test_set_if_available(cfg, model, dtype, *, best_epoch=None):
    test_file = _resolve_test_file_after_training(cfg)
    if test_file and os.path.exists(test_file):
        print(_t("msg_loading_test"))
        with open(test_file, 'rb') as f:
            teDS = dataProcess.load_dataset(f.name)
        if cfg.get('_matrix_label_mapping') is not None:
            dataProcess.align_classification_labels(teDS, cfg['_matrix_label_mapping'])
        teDL = torch.utils.data.DataLoader(teDS, batch_size=cfg['batchSize'], shuffle=False, num_workers=0)
        device = _execution_device(cfg)
        model.load_state_dict(torch.load(cfg['bestDictSavePath'], map_location=device, weights_only=True))
        metrics = validate(model, teDL, dtype, device)
        _print_matrix_evaluation(metrics, 'test', best_epoch=best_epoch)
    return test_file


# Execute complete training pipeline from data loading to model evaluation.
def execute_training(cfg):
    _guard_discrete_overflow(cfg)
    _resolve_execution_device(cfg)
    print(_t("msg_starting_task").format(terminal_time()))

    if 'seed' in cfg:
        random.seed(int(cfg['seed']))
        np.random.seed(int(cfg['seed']))
        torch.manual_seed(int(cfg['seed']))
        _seed_available_accelerators(int(cfg['seed']))

    from common.output_paths import MODEL_OUTPUTS, clear_output_targets, resolve_output_directory
    previous = Path(cfg['outputDir']).expanduser().resolve()
    output = resolve_output_directory(previous, MODEL_OUTPUTS, stage='train')
    cfg['outputDir'] = relative_path(output)
    if cfg.get('processCheckpointDir') and Path(cfg['processCheckpointDir']).expanduser().resolve() == previous / 'checkpoints':
        cfg['processCheckpointDir'] = relative_path(output / 'checkpoints')
    checkpoint_output = _resolve_process_checkpoint_output(cfg)
    clear_output_targets(output, MODEL_OUTPUTS)
    if checkpoint_output is not None:
        clear_output_targets(checkpoint_output, ['epoch_*.pt'])
    out_dir = _prepare_output_paths(cfg)
    from common.training.runtime import TeeLogger
    logger = TeeLogger(Path(out_dir) / 'logs' / 'train.log').start()
    try:
        save_model_parameters(Path(out_dir) / 'paraDict.pt', _saved_config(cfg),
                              engine='matrix')
        cfg['useLinuxTmpModels'] = bool(cfg.get('useLinuxTmpModels', False))
        cfg['tmpFlushEveryNModelSaves'] = int(cfg.get('tmpFlushEveryNModelSaves', 1) or 0)
        cfg.setdefault('tmpFlushFreeRatio', 0.15)
        cfg.setdefault('tmpFlushMinFreeGb', 1.0)
        trDS, vaDS = _load_train_val_datasets(cfg)
        num_cls, class_names = _resolve_class_info(trDS)

        if 'visualConfig' not in cfg:
            _configure_visualization(cfg, trDS, num_cls, class_names, out_dir,)
        else:
            visual_cfg = cfg.get('visualConfig', {}) or {}
            cfg['enableVisualization'] = bool(
                visual_cfg.get( 'enable_visualization', cfg.get('enableVisualization', False),))

        paraDict = _build_para_dict(cfg, trDS, num_cls)
        _save_para_dict(cfg, paraDict)

        print(_t("msg_detected_classes").format(num_cls))

        n_con = _estimate_memory_and_confirm(cfg, trDS, num_cls, paraDict)

        trDL, vaDL, trDL_vis, vaDL_vis = _build_data_loaders(cfg, trDS, vaDS)

        model_mode = cfg.get('modelMode', 'dense')
        model = _initialize_model(cfg, paraDict, num_cls, n_con, model_mode,)

        _apply_zscore_if_needed(cfg, model, trDS)

        _init_landmarks_by_sample_range_when_no_zscore(cfg, model, trDS)

        dtype = _execution_dtype(cfg)
        model = model.to(dtype).to(_execution_device(cfg))

        _save_initial_state(cfg, model)

        visualizer = _prepare_umap_visualizer(cfg, trDS, trDL_vis, vaDL_vis, model, dtype, num_cls,
                                              out_dir, class_names, model_mode)

        model = _compile_dense_model_if_needed(model, model_mode, _execution_device(cfg))

        opt_s, opt_d = _build_optimizers(cfg, model, paraDict, model_mode)


        best_epoch, best_metrics = _run_training_loop(
            cfg, model, trDL, vaDL, trDL_vis, vaDL_vis, dtype, visualizer, opt_s, opt_d)

        # Ensure best model / paraDict / checkpoint files cached in /dev/shm are
        # restored to their original disk paths before reporting success, video
        # generation, or test evaluation.
        _flush_linux_tmp_model_cache(cfg, final=True)

        print(f"\n{_t('task_success')}")

        if visualizer is not None:
            vis_cfg = cfg.get('visualConfig', {}) or {}

            if hasattr(visualizer, 'finalize_frame_storage'):
                visualizer.finalize_frame_storage()

            frame_dir = str(visualizer.output_dir)

            if vis_cfg.get('make_video', True):
                create_umap_video(
                    frame_dir,
                    output_name=vis_cfg.get('video_name', 'umap_training.mp4'),
                    fps=int(vis_cfg.get('fps', 20)),
                    frame_prefix=vis_cfg.get('frame_prefix', 'umap_epoch_'),
                    ffmpeg_path=vis_cfg.get('ffmpeg_path', 'ffmpeg'),
                    crf=int(vis_cfg.get('ffmpeg_crf', 18)),
                    preset=vis_cfg.get('ffmpeg_preset', 'medium'),
                )

        print(_t("msg_model_saved").format(cfg['bestDictSavePath'], cfg['paraDictSavePath'],))

        if best_metrics is not None:
            _print_matrix_evaluation(best_metrics, 'validation', best_epoch=best_epoch)
        evaluated_test_file = _evaluate_test_set_if_available(cfg, model, dtype, best_epoch=best_epoch)
        # Export with the existing model to avoid allocating a second model on
        # the accelerator. This happens after training and checkpoint selection.
        from common.output_paths import default_stage_output
        state = torch.load(cfg['bestDictSavePath'], map_location='cpu', weights_only=True)
        _load_model_state_compatible(model, state.get('model_state_dict', state))
        del state
        model.eval()
        metadata = load_model_parameters(Path(out_dir) / 'paraDict.pt').get('evaluation_metadata', {})
        label_mapping = metadata.get('label_mapping')
        result_dir = default_stage_output(out_dir, 'evaluation_export')
        for split, source in (('validation', cfg['valFile']), ('test', evaluated_test_file)):
            if source:
                values = dict(cfg, testFile=source)
                _export_model_evaluation(values, model, num_cls, dtype, _execution_device(cfg),
                    metadata, label_mapping, result_dir, split)
    finally:
        logger.stop()


# ==========================
# Task Snapshots and Standalone Evaluation
# ==========================
# These entry points reuse the original model construction and validation
# functions. They do not introduce a second numerical training implementation.
def _read_task_snapshot(path, *, require_training_data=True):
    return _prepare_task_values(read_task_config(path),
                                require_training_data=require_training_data)


def _prepare_task_values(cfg, *, require_training_data=True):
    """Normalize the in-memory task assembled by JSON configuration."""
    if not isinstance(cfg, dict):
        raise ValueError(_t('matrix_error_config_object'))
    for key in ('trainFile', 'valFile', 'testFile', 'discreteFile',
                'customKernelFile'):
        value = cfg.get(key)
        if value and str(value).lower() not in {'none', 'null'}:
            candidate = resolve_input_path(value)
            cfg[key] = relative_path(candidate)
    output_value = cfg.get('outputDir') or DEFAULT_OUTPUT_DIR
    output_path = Path(output_value).expanduser()
    cfg['outputDir'] = relative_path(output_path)
    if require_training_data:
        for key in ('trainFile', 'valFile'):
            if not cfg.get(key) or not Path(cfg[key]).is_file():
                raise FileNotFoundError(cfg.get(key) or key)
    if require_training_data and cfg.get('testFile') and not Path(cfg['testFile']).is_file():
        raise FileNotFoundError(cfg['testFile'])
    cfg.setdefault('dtype', 'float32')
    cfg.setdefault('device', 'auto')
    cfg.setdefault('discreteMask', [])
    cfg.setdefault('discreteNumList', [])
    cfg.setdefault('seed', 42)
    cfg['_visual_from_cli'] = True
    if cfg.get('discreteFile') and str(cfg['discreteFile']).lower() != 'none':
        cfg['discreteMask'], cfg['discreteNumList'] = load_discrete_csv(cfg['discreteFile'])
    normalize_kernel_config(cfg)
    if cfg.get('elastic') is not None:
        cfg['lam'], cfg['alpha'] = cfg['elastic']
    return cfg


def _resolve_process_checkpoint_output(cfg):
    """Apply the same path choices to an explicitly selected checkpoint directory."""
    enabled = bool(cfg.get('saveProcessCheckpoints', False)) or (
        not cfg.get('enableVisualization', False) and cfg.get('saveNoVisCheckpoints', False))
    enabled = enabled or bool(cfg.get('saveInitialState', False))
    if not enabled or not cfg.get('processCheckpointDir'):
        return
    from common.output_paths import resolve_output_directory
    directory = Path(cfg['processCheckpointDir']).expanduser().resolve()
    if directory == Path(cfg['outputDir']).expanduser().resolve() / 'checkpoints':
        return
    output = resolve_output_directory(directory, ['epoch_*.pt'], stage='checkpoints')
    cfg['processCheckpointDir'] = relative_path(output)
    return output


def _export_model_evaluation(cfg, model, num_cls, dtype, device, metadata, label_mapping, result_dir, split):
    """Serialize one split using the shared prediction metric definitions."""
    from common.prediction_results import score_predictions, normalize_results, write_prediction_results
    with open(cfg['testFile'], 'rb') as handle:
        dataset = dataProcess.load_dataset(handle.name)
    if label_mapping is not None:
        dataProcess.align_classification_labels(dataset, label_mapping)
    mapping = label_mapping or dataProcess.classification_label_mapping(dataset)
    labels = [str(mapping.get(str(i), mapping.get(i, i))) for i in range(num_cls)]
    expected_features = metadata.get('feature_names_sha256')
    if expected_features:
        import hashlib
        feature_hash = hashlib.sha256(json.dumps(list(map(str, dataset.featureNames)), ensure_ascii=False).encode()).hexdigest()
        if feature_hash != expected_features:
            raise ValueError(_project_message('project_check_014'))
    target = metadata.get('target')
    if target and getattr(dataset, 'labelColName', None) != target:
        raise ValueError(_project_message('project_check_012'))
    loader = torch.utils.data.DataLoader(dataset, batch_size=cfg['batchSize'], shuffle=False, num_workers=0)
    truth, probability, count, ce, reg = [], [], 0, 0.0, 0.0
    with torch.inference_mode():
        for x, y in loader:
            x, y = x.to(dtype=dtype, device=device), y.to(device)
            _, logits, details = model(x, y, return_details=True)
            truth.append(y.cpu())
            probability.append(torch.softmax(logits.float(), 1).cpu())
            ce += float(details['loss_ce'].detach().cpu())
            reg += float(details['loss_reg'].detach().cpu())
            count += len(y)
    if not count:
        raise ValueError(_project_message('project_check_013'))
    positive = metadata.get('report_positive_class_id', labels.index('malignant') if 'malignant' in labels else None)
    scores = score_predictions(torch.cat(truth).numpy(), torch.cat(probability).numpy(), labels, positive_class=positive)
    summary = normalize_results(scores, split=split, label_order=labels, loss=ce/count,
        loss_ce=ce/count, loss_reg=reg/count,
        loss_definition='cross_entropy(label_smoothing=0.1), excludes Elastic regularization')
    write_prediction_results(result_dir, summary)
    print({key: summary[key] for key in ['acc', 'mcc', 'auc', 'precision', 'recall', 'specificity', 'f1']}, flush=True)
    print(_t('train_run_final_metric_saved').format(
        p0=relative_path(result_dir / (split + '_metrics.json'))), flush=True)
    from common.output_paths import print_output_paths
    print_output_paths([result_dir])
    return summary

def evaluate_existing(task_dir, config_path=None, *, evaluation_cfg=None, output_dir=None, split='test'):
    """Evaluate saved best weights on Test without reading Train or Validation."""
    task = Path(task_dir).expanduser().resolve()
    cfg = (_prepare_task_values(evaluation_cfg, require_training_data=False) if evaluation_cfg
           else _read_task_snapshot(config_path or task / 'paraDict.pt', require_training_data=False))
    if not cfg.get('testFile'):
        raise ValueError(_t('prediction_test_required'))
    _resolve_execution_device(cfg)
    from common.output_paths import default_stage_output, resolve_output_directory
    result_dir = resolve_output_directory(evaluation_split_output(task, output_dir, split),
        [split + '_metrics.json'], stage='predict', forbidden_roots=[task])
    best_path = task / 'bestStatDict.pt'
    if not best_path.is_file():
        raise FileNotFoundError(best_path)
    para_path = task / 'paraDict.pt'
    if not para_path.is_file():
        raise FileNotFoundError(para_path)
    para_dict = model_parameter_values(para_path)
    metadata = load_model_parameters(para_path).get('evaluation_metadata', {})
    label_mapping = metadata.get('label_mapping')
    num_cls = int(para_dict['numCls'])
    n_con = int(para_dict['feaLen']) - len(para_dict.get('discreteNumList', []))
    model = _initialize_model(cfg, para_dict, num_cls, n_con, cfg.get('modelMode', 'dense'))
    dtype = _execution_dtype(cfg)
    device = _execution_device(cfg)
    model = model.to(dtype).to(device)
    state = torch.load(best_path, map_location=device, weights_only=True)
    _load_model_state_compatible(model, state.get('model_state_dict', state))
    model.eval()
    print(f'Prediction model device: {next(model.parameters()).device}; input device: {device}; dtype: {dtype}', flush=True)
    return _export_model_evaluation(cfg, model, num_cls, dtype, device, metadata, label_mapping, result_dir, split)

# ==========================
# Guided Training Parameter Sequence
# ==========================
# Define the interactive workflow.

def _matrix_guided_discrete(path):
    """Validate a manually selected discrete-feature table before loading it."""
    _matrix_existing_file(path)
    frame = pd.read_csv(path)
    if not {'index', 'dim'}.issubset(frame.columns):
        raise ValueError(_t('guided_discrete_columns'))
    indices = pd.to_numeric(frame['index'], errors='raise').to_numpy()
    dimensions = pd.to_numeric(frame['dim'], errors='raise').to_numpy()
    if (not np.isfinite(indices).all() or not np.isfinite(dimensions).all()
            or np.any(indices < 0) or np.any(dimensions <= 0)
            or np.any(indices != np.floor(indices)) or np.any(dimensions != np.floor(dimensions))
            or len(set(indices)) != len(indices)):
        raise ValueError(_t('guided_discrete_values'))
    return load_discrete_csv(path)


def _matrix_guided_optimizer(value, default, optimizer_name):
    """Validate literal optimizer options on an independent CPU parameter."""
    import ast
    import math
    text = value.strip() or default
    try:
        number = float(text)
    except ValueError:
        expression = ast.parse('dict(' + text + ')', mode='eval').body
        if expression.args or any(item.arg is None for item in expression.keywords):
            raise ValueError(_t('err_invalid_format'))
        options = {item.arg: ast.literal_eval(item.value) for item in expression.keywords}
    else:
        if not math.isfinite(number):
            raise ValueError(_t('guided_finite_number'))
        rendered = f'{number:.8f}'.rstrip('0').rstrip('.') or '0'
        text = 'lr=' + rendered
        options = {'lr': float(rendered)}
    def finite(item):
        if isinstance(item, (int, float)) and not isinstance(item, bool) and not math.isfinite(item):
            raise ValueError(_t('guided_finite_number'))
        if isinstance(item, (tuple, list)):
            for element in item:
                finite(element)
    for item in options.values():
        finite(item)
    optimizer = getattr(torch.optim, optimizer_name)
    optimizer([torch.nn.Parameter(torch.zeros(1))], **options)
    return text


def _matrix_guided_validation(key, raw, value, values, actions):
    """Check guided values without changing valid settings or training defaults."""
    bool_keys = {'checkpointChunks', 'updateMu', 'updateStd', 'zScoreNorm',
                 'pinOffload', 'wPerFeature', 'votePerComb'}
    if key == 'modelMode' and raw not in ('', '1', '2'):
        raise ValueError(_t('err_invalid_choice'))
    if key in bool_keys and raw.lower() not in ('', 'y', 'n'):
        raise ValueError(_t('err_invalid_yn'))
    if key in {'trainFile', 'valFile', 'testFile'}:
        _matrix_existing_file(value)
    if key == 'outputDir':
        path = Path(value).expanduser()
        parent = path
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if (path.exists() and not path.is_dir()) or not parent.is_dir():
            raise ValueError(_t('guided_output_directory_file').format(path=value))
    if key == 'discreteFile' and value and str(value).lower() not in {'none', 'null'}:
        _matrix_existing_file(value)
        load_discrete_csv(value)
    if key in {'device', 'offloadDevice'}:
        from common.execution_device import select_device
        if key == 'offloadDevice':
            torch.device(value)
        select_device(value)
    if key == 'seed' and not 0 <= value < 2 ** 32:
        raise ValueError(_t('guided_seed_range'))
    if key in {'elastic', 'elasticPos', 'elasticW', 'elasticVote'}:
        if not all(np.isfinite(item) for item in value):
            raise ValueError(_t('guided_finite_number'))
    if key in actions and key not in {'discreteFile', 'trainFile', 'valFile', 'testFile'}:
        probe = {key: value}
        _matrix_validate_edit(probe, key, value, actions=actions)
    return value


def get_workflow():
    v_file = lambda p, d: (True, p.strip("'\"")) if os.path.exists(p.strip("'\"")) else (False, _t("err_file_not_exist"))
    v_def = lambda v, d, default: (True, v if v else default)
    v_int = lambda v, d, default: (True, int(v) if v.strip() else default) if (v.isdigit() or not v.strip()) else (False, _t("err_enter_num"))
    v_list = lambda v, d, default: (True, [int(x) for x in v.split()] if v.strip() else default) if (not v.strip() or all(x.isdigit() for x in v.split())) else (False, _t("err_invalid_format"))
    v_bool = lambda v, d, default: (True, v.lower() == 'y' if v.strip() else default)
    
    v_float = lambda v, d, default: (True, float(v)) if v else (True, default)
    
    def v_opt_params(v, d, default_str):
        try:
            name = d.get('denseOpt', 'AdamW') if default_str == 'lr=0.001' else d.get('sparseOpt', 'SparseAdam')
            return True, _matrix_guided_optimizer(v, default_str, name)
        except (ValueError, TypeError, SyntaxError, OverflowError) as exc:
            return False, _t('guided_invalid_value').format(error=str(exc))

    v_s_opt = lambda v, d: (True, v if v else "SparseAdam") if v in ["", "SparseAdam", "Adagrad", "SGD"] else (False, _t("err_invalid_choice"))
    v_d_opt = lambda v, d: (True, v if v else "AdamW") if v in ["", "AdamW", "Adam", "SGD", "RMSprop"] else (False, _t("err_invalid_choice"))
    
    def v_elastic(v, d, default):
        if not v.strip():
            return True, default
        try:
            parts = v.split()
            if len(parts) != 2:
                return False, _t("err_elastic_format")
            lam, alpha = float(parts[0]), float(parts[1])
            if lam < 0 or alpha < 0 or alpha > 1:
                return False, _t("err_elastic_bounds")
            return True, [lam, alpha]
        except ValueError:
            return False, _t("err_elastic_format")
            
    def v_zscore(v, d):
        val = v.strip().lower()
        if val == 'y':
            return True, True
        elif val in ['n', '']:
            return True, False
        else:
            return False, _t("err_invalid_yn")

    def prompt_kernel(_d):
        return (
            _t("train_step_kernel")
            + "\n [1] rbf"
            + "\n [2] euclidean / l2"
            + "\n [3] cosine / cos"
            + "\n [4] poly / polynomial"
            + "\n [5] custom"
        )

    def v_kernel(v, d):
        raw = v.strip().lower()
        if raw == "":
            raw = "rbf"
        elif raw == "1":
            raw = "rbf"
        elif raw == "2":
            raw = "euclidean"
        elif raw == "3":
            raw = "cosine"
        elif raw == "4":
            raw = "poly"
        elif raw == "5":
            raw = "custom"
        try:
            return True, canonical_kernel_name(raw)
        except Exception as e:
            return False, format_exception(e)

    def prompt_custom_kernel_file(d):
        return _t(
            "train_step_customKernelFile")

    def v_custom_kernel_file(v, d):
        path = _clean_optional_path(v)
        try:
            if canonical_kernel_name(d.get("kernel", "rbf")) != "custom":
                return True, ""
            if not path:
                return False, _t("err_custom_kernel_file_required")
            if not os.path.isfile(path):
                return False, _t("err_custom_kernel_file_not_found").format(path=path)
            if not path.lower().endswith(".py"):
                return False, _t("err_custom_kernel_file_ext").format(path=path)
            path = os.path.abspath(path)
            d["customKernelFile"] = path
            d["custom_kernel_file"] = path
            return True, path
        except Exception as e:
            return False, format_exception(e)

    def prompt_custom_kernel_func(d):
        return _t(
            "train_step_customKernelFunc")

    def v_custom_kernel_func(v, d):
        try:
            if canonical_kernel_name(d.get("kernel", "rbf")) != "custom":
                return True, ""
            func_name = str(v or "").strip() or "custom_kernel"
            d["customKernelFunc"] = func_name
            d["custom_kernel_func"] = func_name
            # Load here so the user gets immediate feedback before training begins.
            d["custom_kernel"] = load_custom_kernel_from_file(d.get("customKernelFile"), func_name)
            return True, func_name
        except Exception as e:
            return False, format_exception(e)

    def prompt_kernel_kwargs(d):
        kernel = d.get("kernel", "rbf")
        return (_t("train_step_kernelKwargs")+ "\n  " + kernel_kwargs_help(kernel))

    def v_kernel_kwargs(v, d):
        try:
            kwargs = parse_kernel_kwargs_cfg(v)
            kwargs = validate_kernel_kwargs(d.get("kernel", "rbf"), kwargs, custom_kernel=d.get("custom_kernel", None))
            d["kernel_kwargs"] = kwargs
            return True, v.strip()
        except Exception as e:
            return False, format_exception(e)

    prompt_outputDir = _t("train_step_outputDir")

    steps = {
        "trainFile":         Step("trainFile",         _t("train_step_trainFile"),        v_file, "valFile"),
        "valFile":           Step("valFile",           _t("train_step_valFile"),          v_file, "askTest"),
        "askTest":           Step("askTest",           _t("train_step_askTest"),          lambda v, d: (v.strip().lower() in ['y', 'yes', 'n', 'no', '1', '0', 'true', 'false', 
                                                                                          ''],(_t('err_invalid_yn') if get_language() == 'cn' and v.strip().lower() not in ['y', 'yes', 'n', 'no', '1', '0', 'true', 'false', ''] else (v.strip().lower() if v.strip() else 'n'))),"testFile"),
        "testFile":          Step("testFile",          _t("train_step_testFile"),         v_file, "outputDir"),
        "outputDir":         Step("outputDir",         prompt_outputDir,                  lambda v, d: v_def(v, d, DEFAULT_OUTPUT_DIR), "modelMode"),
        
        "modelMode":         Step("modelMode",         _t("step_model_mode_prompt"),      lambda v, d: (True, "sparse" if v == '2' else "dense"), "kernel"),
        "kernel":            Step("kernel",            prompt_kernel,                      v_kernel, "customKernelFile"),
        "customKernelFile":  Step("customKernelFile",  prompt_custom_kernel_file,          v_custom_kernel_file, "customKernelFunc"),
        "customKernelFunc":  Step("customKernelFunc",  prompt_custom_kernel_func,          v_custom_kernel_func, "kernelKwargs"),
        "kernelKwargs":      Step("kernelKwargs",      prompt_kernel_kwargs,               v_kernel_kwargs, "numLM"),
        "numLM":             Step("numLM",             _t("train_step_numLM"),            lambda v, d: v_int(v, d, 1024), "lmChunkSize"),
        "lmChunkSize":       Step("lmChunkSize",       _t("train_step_lmChunkSize"),      lambda v, d: v_int(v, d, 128), "checkpointChunks"),
        "checkpointChunks":  Step("checkpointChunks",  _t("train_step_checkpointChunks"), lambda v, d: v_bool(v, d, True), "discreteFile"),
        "discreteFile":      Step("discreteFile",      _t("train_step_discreteFile"),     lambda v, d: (True, v), "updateMu"),
        "updateMu":          Step("updateMu",          _t("train_step_updateMu"),         lambda v, d: v_bool(v, d, True), "updateStd"),
        "updateStd":         Step("updateStd",         _t("train_step_updateStd"),        lambda v, d: v_bool(v, d, False), "zScoreNorm"),
        "zScoreNorm":        Step("zScoreNorm",        _t("train_step_zScore"),           v_zscore,           "offloadDevice"),
        'offloadDevice':     Step( 'offloadDevice',    _t('train_step_offloadDevice'),    lambda v, d: v_def(v, d, "cpu"), "expandOn"),
        "expandOn":          Step("expandOn",          _t("train_step_expandOn"),         lambda v, d: v_def(v, d, "compute"), "pinOffload"),
        'pinOffload':        Step( 'pinOffload',       _t('train_step_pinOffload'),       lambda v, d: v_bool(v, d, True), "wPerFeature" ),
        'wPerFeature':       Step( 'wPerFeature',      _t('train_step_wPerFeature'),      lambda v, d: v_bool(v, d, True), "votePerComb"),
        'votePerComb':       Step( 'votePerComb',      _t('train_step_votePerComb'),      lambda v, d: v_bool(v, d, True), "elasticMode"),
        "elasticMode":       Step("elasticMode",       "",                                lambda v, d: (True, v), "elastic"),
        "elastic":           Step("elastic",           _t("train_step_elastic"),          lambda v, d: v_elastic(v, d, [0.01, 0.5]), "optMode"),
        "elasticPos":        Step("elasticPos",        _t("train_step_elasticPos"),       lambda v, d: v_elastic(v, d, [0.01, 0.5]), "elasticW"),
        "elasticW":          Step("elasticW",          _t("train_step_elasticW"),         lambda v, d: v_elastic(v, d, [0.01, 0.5]), "elasticVote"),
        "elasticVote":       Step("elasticVote",       _t("train_step_elasticVote"),      lambda v, d: v_elastic(v, d, [0.01, 0.5]), "optMode"),
        
        "optMode":           Step("optMode",           "",                                lambda v, d: (True, v), "sparseOpt"),
        "sparseOpt":         Step("sparseOpt",         _t("train_step_sparseOpt"),        v_s_opt, "sparseLR"),
        "sparseLR":          Step("sparseLR",          _t("train_step_sparseLR"),         lambda v, d: v_opt_params(v, d, "lr=0.01"), "denseOpt"),
        "sparsePosLR":       Step("sparsePosLR",       _t("train_step_sparsePosLR"),      lambda v, d: v_opt_params(v, d, "lr=0.01"), "sparseWLR"),
        "sparseWLR":         Step("sparseWLR",         _t("train_step_sparseWLR"),        lambda v, d: v_opt_params(v, d, "lr=0.01"), "sparseVoteLR"),
        "sparseVoteLR":      Step("sparseVoteLR",      _t("train_step_sparseVoteLR"),     lambda v, d: v_opt_params(v, d, "lr=0.01"), "denseOpt"),
        
        "denseOpt":          Step("denseOpt",          _t("train_step_denseOpt"),         v_d_opt, "denseLR"),
        "denseLR":           Step("denseLR",           _t("train_step_denseLR"),          lambda v, d: v_opt_params(v, d, "lr=0.001"), "batchSize"),
        "batchSize":         Step("batchSize",         _t("train_step_batchSize"),        lambda v, d: v_int(v, d, 64), "gradAccumSteps"),
        "gradAccumSteps":    Step("gradAccumSteps",    _t("train_step_gradAccumSteps"), lambda v, d: v_int(v, d, 1), "epoches"),
        "epoches":           Step("epoches",           _t("train_step_epoches"),          lambda v, d: v_int(v, d, 10000), "earlyStopThres"),
        "earlyStopThres":    Step("earlyStopThres",    _t("train_step_earlyStopThres"),   lambda v, d: v_int(v, d, 500), "device"),
        "device":            Step("device",            _t("train_step_device"),           lambda v, d: v_def(v, d, "auto"), "dtype"),
        "dtype":             Step("dtype",             _t("train_step_dtype"),            lambda v, d: v_def(v, d, "float32"), "seed"),
        "seed":              Step("seed",              _t("train_step_seed"),             lambda v, d: v_int(v, d, 42), None)
    }
    actions = _training_parameter_actions()
    for key, step in steps.items():
        original = step.validate_fn
        def checked(raw, values, key=key, original=original):
            try:
                ok, value = original(raw, values)
                if not ok:
                    return ok, value
                return True, _matrix_guided_validation(key, raw, value, values, actions)
            except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError) as exc:
                return False, _t('guided_invalid_value').format(error=str(exc))
        step.validate_fn = checked
    return steps


# ==========================
# Original Command-Line Parameter Definitions
# ==========================
# Define command-line arguments.
def get_dynamic_parser():
    from common.cli_help import ArgumentParser
    parser = ArgumentParser(description=_t("train_script_desc"),add_help=True)
    parser.add_argument('--yes', action='store_true', help=_t('matrix_flow_yes_help'))
    parser.add_argument('--help-topic', nargs='?', const='cli', choices=('cli',), help=_t('matrix_help_cli'))
    parser.add_argument('-tr', '--trainFile', required=True, help=_t("train_file_desc"))
    parser.add_argument('-va', '--valFile', required=True, help=_t("val_file_desc"))
    parser.add_argument('-te', '--testFile', type=str, default=None, help=_t("test_file_desc"))
    parser.add_argument('-od', '--outputDir', default=DEFAULT_OUTPUT_DIR, help=_t("train_output_dir_desc"))
    parser.add_argument('-lm', '--numLM', type=int, default=1024, help=_t("num_lm_desc"))
    parser.add_argument('-lcs','--lmChunkSize', type=int, default=128, help=_t("lm_chunk_size_desc"))
    parser.add_argument('-cpc','--checkpointChunks', default=True, choices=['True', 'False'], help=_t("checkpoint_chunks_desc"))
    parser.add_argument('-df', '--discreteFile', type=str, default=None, help=_t("discrete_file_desc"))
    parser.add_argument('-el', '--elastic', type=float, nargs=2, default=[0.01, 0.5], help=_t("elastic_desc"))
    parser.add_argument('-mm', '--modelMode', default='dense', choices=['dense', 'sparse'], help=_t("model_mode_desc"))
    parser.add_argument('--kernel', type=str, default='rbf',
                        choices=['rbf', 'rbf_like', 'rbf-like', 'euclidean', 'l2', 'cosine', 'cos', 'poly', 'polynomial', 'custom'],help=_t('kernel_desc'))
    parser.add_argument('--kernelKwargs', type=str, default='',help=_t('kernel_kwargs_desc'))
    parser.add_argument('--customKernelFile', type=str, default='',help=_t('custom_kernel_file_desc'))
    parser.add_argument('--customKernelFunc', type=str, default='custom_kernel',help=_t('custom_kernel_func_desc'))
    parser.add_argument('-elp', '--elasticPos', type=float, nargs=2, default=None,help=_t("elastic_pos_desc"))
    parser.add_argument('-elw', '--elasticW', type=float, nargs=2, default=None,help=_t("elastic_w_desc"))
    parser.add_argument('-elv', '--elasticVote', type=float, nargs=2, default=None,help=_t("elastic_vote_desc"))

    parser.add_argument('-umu', '--updateMu', default=True, choices=['True', 'False'], help=_t("update_mu_desc"))
    parser.add_argument('-ustd', '--updateStd', default=False, choices=['True', 'False'], help=_t("update_std_desc"))
    parser.add_argument('-zn', '--zScoreNorm', default=False, choices=['True', 'False'], help=_t("zscore_desc"))
    parser.add_argument('-old', '--offloadDevice', type=str, default='cpu', help=_t("offload_device_desc"))
    parser.add_argument('-eo','--expandOn', choices=['gpu', 'compute', 'offload', 'cpu', 'table'], default='compute', help=_t("expand_on_desc"))
    parser.add_argument('-pol','--pinOffload', default=True, choices=['True', 'False'], help=_t("pin_offload_desc"))
    parser.add_argument('-wpf','--wPerFeature', default=True, choices=['True', 'False'], help=_t("w_per_feature_desc"))
    parser.add_argument('-vpc','--votePerComb', default=True, choices=['True', 'False'], help=_t("vote_per_comb_desc"))
    parser.add_argument('-bs', '--batchSize', type=int, default=64, help=_t("batch_size_desc"))
    parser.add_argument('-gas', '--gradAccumSteps', type=int, default=1, help=_t("grad_accum_steps_desc"))
    parser.add_argument('-ep', '--epoches', type=int, default=10000, help=_t("epoches_desc"))
    parser.add_argument('-st', '--earlyStopThres', type=int, default=500, help=_t("early_stop_thres_desc"))
    parser.add_argument('-dv', '--device', default='auto', help=_t("device_desc"))
    parser.add_argument('-dt', '--dtype', default='float32', choices=['float32', 'float16'],help=_t("dtype_desc"))
    parser.add_argument('--seed', type=int, default=42, help=_t("seed_desc"))
    parser.add_argument('-om', '--optMode', default='global', choices=['global', 'custom'], help=_t("opt_mode_desc"))
    parser.add_argument('-so', '--sparseOpt', default='SparseAdam', choices=['SparseAdam', 'Adagrad', 'SGD'], help=_t("sparse_opt_desc"))
    parser.add_argument('-slr', '--sparseLR', type=str, default="lr=0.01", help=_t("sparse_lr_desc"))
    parser.add_argument('-splr', '--sparsePosLR', type=str, default="lr=0.01")
    parser.add_argument('-swlr', '--sparseWLR', type=str, default="lr=0.01")
    parser.add_argument('-svlr', '--sparseVoteLR', type=str, default="lr=0.01")
    parser.add_argument('-do', '--denseOpt', default='AdamW', choices=['AdamW', 'Adam', 'SGD', 'RMSprop'], help=_t("dense_opt_desc"))
    parser.add_argument('-dlr', '--denseLR', type=str, default="lr=0.001", help=_t("dense_lr_desc"))
        # Visualization options.
    parser.add_argument('--enableVis', dest='enableVisualization', action='store_true', help=_t('enable_vis_desc'))
    parser.add_argument('--disableVis', dest='enableVisualization', action='store_false', help=_t('disable_vis_desc'))
    parser.set_defaults(enableVisualization=False)
    parser.add_argument('--visTemplate', default='default', help=_t('vis_template_desc_arg'))
    parser.add_argument('--saveVisConfig', default=None, help=_t('save_vis_config_desc_arg'))
    parser.add_argument('--visOverrides', default=None, help=_t('vis_overrides_desc_arg'))
    parser.add_argument('--visInterval', type=int, default=None, help=_t('vis_interval_desc_arg'))
    parser.add_argument('--visFps', type=int, default=None, help=_t('vis_fps_desc_arg'))
    parser.add_argument('--visVideoName', default=None, help=_t('vis_video_name_desc_arg'))
    parser.add_argument('--samplePointSize', type=float, default=None, help=_t('sample_point_size_desc_arg'))
    parser.add_argument('--landmarkPointSize', type=float, default=None, help=_t('landmark_point_size_desc_arg'))
    parser.add_argument('--wrongPointSize', type=float, default=None, help=_t('wrong_point_size_desc_arg'))
    trajectory_group = parser.add_mutually_exclusive_group()
    trajectory_group.add_argument('--showLandmarkTrajectory', dest='showLandmarkTrajectory',
                                  action='store_true', default=None,
                                  help=_t('show_landmark_trajectory_desc_arg'))
    trajectory_group.add_argument('--hideLandmarkTrajectory', dest='showLandmarkTrajectory',
                                  action='store_false',
                                  help=_t('hide_landmark_trajectory_desc_arg'))
    parser.add_argument('--landmarkTrajectoryInterval', type=int, default=None,
                        help=_t('landmark_trajectory_interval_desc_arg'))
    parser.add_argument('--landmarkTrajectoryWindow', type=int, default=None,
                        help=_t('landmark_trajectory_window_desc_arg'))
    parser.add_argument('--landmarkTrajectoryAlpha', type=float, default=None,
                        help=_t('landmark_trajectory_alpha_desc_arg'))
    parser.add_argument('--landmarkTrajectoryLinewidth', type=float, default=None,
                        help=_t('landmark_trajectory_linewidth_desc_arg'))
    parser.add_argument('--landmarkTrajectoryFadeOut', default=None,
                        help=_t('landmark_trajectory_fade_out_desc_arg'))
    parser.add_argument('--landmarkTrajectoryFadeBasis', choices=['epoch', 'time'], default=None,
                        help=_t('landmark_trajectory_fade_basis_desc_arg'))
    parser.add_argument('--landmarkTrajectoryFadeRule',
                        choices=['older_than', 'before', 'after'], default=None,
                        help=_t('landmark_trajectory_fade_rule_desc_arg'))
    parser.add_argument('--landmarkTrajectoryFadeTimeUnit',
                        choices=['seconds', 'minutes'], default=None,
                        help=_t('landmark_trajectory_fade_time_unit_desc_arg'))
    parser.add_argument('--landmarkTrajectoryFadeAlphaScale', type=float, default=None,
                        help=_t('landmark_trajectory_fade_alpha_scale_desc_arg'))
    parser.add_argument('--sampleAlpha', type=float, default=None, help=_t('sample_alpha_desc_arg'))
    parser.add_argument('--landmarkAlpha', type=float, default=None, help=_t('landmark_alpha_desc_arg'))
    parser.add_argument('--wrongAlpha', type=float, default=None, help=_t('wrong_alpha_desc_arg'))
    parser.add_argument('--visDpi', type=int, default=None, help=_t('vis_dpi_desc_arg'))
    parser.add_argument('--visFigsize', default=None, help=_t('vis_figsize_desc_arg'))
    parser.add_argument('--sampleColorPalette', default=None, help=_t('sample_palette_desc_arg'))
    parser.add_argument('--landmarkColorPalette', default=None, help=_t('landmark_palette_desc_arg'))
    parser.add_argument('--classColors', default=None, help=_t('class_colors_desc_arg'))
    parser.add_argument('--landmarkColors', default=None, help=_t('landmark_colors_desc_arg'))
    parser.add_argument('--classNameMap', default=None, help=_t('class_name_map_desc_arg'))
    parser.add_argument('--makeVideo', default=None, type=lambda x: str(x).lower() in ("1", "true", "y", "yes"), help=_t('make_video_desc_arg'))
    tmp_group = parser.add_mutually_exclusive_group()
    tmp_group.add_argument('--useLinuxTmpFrames', dest='useLinuxTmpFrames', action='store_true', default=None, help=_t('use_linux_tmp_frames_desc_arg'))
    tmp_group.add_argument('--noLinuxTmpFrames', dest='useLinuxTmpFrames', action='store_false', help=_t('no_linux_tmp_frames_desc_arg'))
    parser.add_argument('--tmpFlushEveryNFrames', type=int, default=None, help=_t('tmp_flush_every_n_frames_desc_arg'))
    parser.add_argument('--tmpFlushFreeRatio', type=float, default=None, help=_t('tmp_flush_free_ratio_desc_arg'))
    parser.add_argument('--tmpFlushMinFreeGb', type=float, default=None, help=_t('tmp_flush_min_free_gb_desc_arg'))

    model_tmp_group = parser.add_mutually_exclusive_group()
    model_tmp_group.add_argument('--useLinuxTmpModels', dest='useLinuxTmpModels', action='store_true', default=None, help=_t('use_linux_tmp_models_desc_arg'))
    model_tmp_group.add_argument('--noLinuxTmpModels', dest='useLinuxTmpModels', action='store_false', help=_t('no_linux_tmp_models_desc_arg'))
    parser.add_argument('--tmpFlushEveryNModelSaves', type=int, default=None, help=_t('tmp_flush_every_n_model_saves_desc_arg'))

    # Process weights support later plotting with or without real-time visualization.
    parser.add_argument('--saveProcessCheckpoints', action='store_true', default=False, help=_t('save_process_ckpt_desc_arg'))
    parser.add_argument('--saveInitialState', action='store_true', default=False, help=_t('save_initial_state_desc_arg'))
    parser.add_argument('--keepLastProcessCheckpoints', type=int, default=0, help=_t('keep_last_process_ckpt_desc_arg'))
    parser.add_argument('--saveNoVisCheckpoints', action='store_true', default=False, help=_t('save_no_vis_ckpt_desc_arg'))
    parser.add_argument('--checkpointInterval', type=int, default=0, help=_t('checkpoint_interval_desc_arg'))
    parser.add_argument('--checkpointEpochBase', type=int, choices=(0, 1), default=0, help=_t('checkpoint_epoch_base_desc_arg'))
    parser.add_argument('--checkpointEpochs', default='', help=_t('checkpoint_epochs_desc_arg'))
    parser.add_argument('--processCheckpointDir', default=None, help=_t('process_checkpoint_dir_desc_arg'))

    parser.add_argument('--lang', choices=['en', 'cn'], default=get_language(), help=_t('lang_desc'))
    return parser


# ==========================
# Training Entry and Help Menu
# ==========================
# Keep the original three menu actions and the original training CLI intact.
# Model files, execution and evaluation share the original training implementation.
def _training_parameter_group(name):
    if name in {'trainFile', 'valFile', 'testFile', 'outputDir', 'discreteFile'}:
        return 'data'
    if name in {'numLM', 'lmChunkSize', 'checkpointChunks', 'modelMode', 'kernel',
                'kernelKwargs', 'customKernelFile', 'customKernelFunc', 'updateMu',
                'updateStd', 'zScoreNorm', 'offloadDevice', 'expandOn',
                'pinOffload', 'wPerFeature', 'votePerComb'}:
        return 'model'
    if name in {'elastic', 'elasticPos', 'elasticW', 'elasticVote'}:
        return 'regularization'
    if name in {'optMode', 'sparseOpt', 'sparseLR', 'sparsePosLR', 'sparseWLR',
                'sparseVoteLR', 'denseOpt', 'denseLR'}:
        return 'optimizer'
    if name in {'batchSize', 'gradAccumSteps', 'epoches', 'earlyStopThres',
                'device', 'dtype', 'seed'}:
        return 'training'
    if name in {'evaluate', 'evaluation_config',
                'validation_file', 'test_file', 'yes', 'lang'}:
        return 'commands'
    return 'visualization'


def _training_parameter_actions():
    CONTROL_FIELDS = {'config', 'engine', 'overrides', 'help_topic', 'yes', 'lang'}
    return {action.dest: action for action in get_dynamic_parser()._actions
            if action.dest not in {'help', '==SUPPRESS==', *CONTROL_FIELDS} and action.option_strings}


def _training_parameter_detail(name, action, values=None):
    """Render current values and path context without changing any setting."""
    kind = _training_parameter_kind(name, action)
    is_path = kind == _t('matrix_parameter_path_type')
    description = action.help or _t(_STEP_HELP_KEYS.get(name, ''))
    current = values[name] if values is not None and name in values else action.default
    current_text = json.dumps(display_path(current), ensure_ascii=False, default=str)
    lines = [
        _t('matrix_training_parameter_name').format(name=name),
        _t('matrix_training_parameter_type').format(kind=kind),
        _t('matrix_parameter_description').format(description=description),
        _t('matrix_parameter_current_value').format(value=current_text),
    ]
    if action.choices:
        lines.append(_t('matrix_parameter_optional').format(values=' / '.join(map(str, action.choices))))
    if action.option_strings:
        lines.append(_t('matrix_training_parameter_cli').format(flags=', '.join(action.option_strings)))
    if is_path:
        lines.append('')
        lines.append(_t('matrix_parameter_current_location').format(path=str(Path.cwd().resolve())))
    _help_panel(_t('matrix_training_parameter_title').format(name=name), '\n'.join(lines))


def _training_parameter_kind(name, action):
    """Return the localized logical type used by every parameter-help view."""
    is_path = (name.lower().endswith(('file', 'dir', 'path')) or
               name in {'evaluation_config', 'saveVisConfig',
                        'processCheckpointDir'})
    if is_path:
        kind = _t('matrix_parameter_path_type')
    elif action.nargs in (2, '*', '+'):
        kind = _t('matrix_training_parameter_list_type')
    elif action.type is int:
        kind = _t('matrix_training_parameter_integer_type')
    elif action.type is float:
        kind = _t('matrix_training_parameter_float_type')
    elif (isinstance(action.default, bool) or action.const is True or action.const is False or
          name == 'makeVideo' or
          action.choices and set(map(str, action.choices)) <= {'True', 'False'}):
        kind = _t('matrix_training_parameter_switch_type')
    else:
        kind = _t('matrix_parameter_text_type')
    return kind


def _training_parameter_rows(names, values=None):
    """Render category contents with the same fields as single-parameter help."""
    actions = _training_parameter_actions()
    from common.cli_help import indent_help_text
    rows = []
    for name in names:
        action = actions[name]
        current = values[name] if values is not None and name in values else action.default
        rows.append(f'- {name} = {json.dumps(display_path(current), ensure_ascii=False, default=str)}')
        rows.append(indent_help_text(_t('matrix_parameter_summary_type').format(
            kind=_training_parameter_kind(name, action), description=action.help or '')))
        rows.append(indent_help_text(_t('matrix_parameter_summary_cli').format(
            flags=', '.join(action.option_strings))))
    return '\n'.join(rows)


def _training_parameter_catalog():
    groups = ('data', 'model', 'regularization', 'optimizer', 'training',
              'visualization', 'commands')
    print('\n--- ' + _t('matrix_help_browse_parameters') + ' ---')
    choices = ('all', *groups)
    menu_rows = []
    for index, group in enumerate(choices, 1):
        label = (_t('matrix_parameter_all') if group == 'all'
                 else _t('matrix_training_parameter_group_' + group))
        menu_rows.append((str(index), label))
    menu_rows.append(_t('matrix_prompt_nav'))
    print_menu(menu_rows)
    while True:
        choice = input(_t('matrix_training_parameter_select_prompt')).strip().lower()
        if choice == 'b':
            return
        if choice == '?':
            _help_panel(_t('matrix_help_browse_parameters'),
                        _t('matrix_training_parameter_catalog_instruction'))
            continue
        if choice.isdigit() and 1 <= int(choice) <= len(choices):
            group = choices[int(choice) - 1]
            actions = _training_parameter_actions()
            names = [name for name in actions
                     if group == 'all' or _training_parameter_group(name) == group]
            title = (_t('matrix_parameter_all') if group == 'all'
                     else _t('matrix_training_parameter_group_' + group))
            _help_panel(title, _training_parameter_rows(names))
            return
        print(_t('invalid_choice'))


def _training_parameter_query():
    actions = _training_parameter_actions()
    while True:
        query = input(_t('matrix_original_help_query')).strip().lower()
        if query == 'b':
            return
        if query == '?':
            _help_panel(_t('matrix_training_parameter_query_title'),
                        _t('matrix_original_help_query_help'))
            continue
        if not query:
            continue
        exact = next((name for name in actions if name.lower() == query), None)
        if exact:
            _training_parameter_detail(exact, actions[exact])
            return
        matches = [name for name, action in actions.items()
                   if query in name.lower() or query in (action.help or '').lower() or
                   any(query in flag.lower() for flag in action.option_strings)]
        if not matches:
            print(_t('matrix_original_help_no_match'))
            continue
        if len(matches) == 1:
            _training_parameter_detail(matches[0], actions[matches[0]])
            return
        print(_t('matrix_parameter_matches_found').format(count=len(matches)))
        for name in matches:
            print('- ' + name + ': ' + (actions[name].help or ''))
        print(_t('matrix_parameter_query_exact'))
        return


def _show_train_help():
    from common.configuration import show_workflow_help
    from train import build_parser
    show_workflow_help('train', build_parser())



# ==========================
# Managed-Task Interactive Shell
# ==========================
# These prompts follow the sequence/image tool's select, inspect, edit,
# preview, confirm, run order. The numerical matrix training path is reused.
class _MatrixBack(Exception):
    """Return from the current operation to the training main menu."""


def _matrix_input(title, question, *, default=None, required=True, path=False,
                  description=None, validator=None, preserve_quotes=False):
    """Read one contextual value, with a back command and parameter help."""
    print(f"\n--- {title} ---")
    hint = _t('matrix_flow_hint_path') if path else _t('matrix_flow_hint_text')
    print(hint + (' ' + _t('matrix_flow_required') if required else ''))
    if default is not None:
        print(_t('matrix_flow_current').format(value=display_path(default) or _t('value_not_set')))
    print_menu(_t('matrix_prompt_nav') + '\n')
    while True:
        raw = input(question + '\n>> ').strip()
        if not preserve_quotes:
            raw = raw.strip('"\'')
        if raw.lower() == 'b':
            raise _MatrixBack
        if raw == '?':
            body = '\n'.join((
                _t('matrix_training_parameter_name').format(name=title),
                _t('matrix_training_parameter_type').format(
                    kind=_t('matrix_parameter_path_type') if path else _t('matrix_parameter_text_type')),
                _t('matrix_parameter_description').format(description=description or question),
                _t('matrix_parameter_current_value').format(
                    value=json.dumps(display_path(default), ensure_ascii=False)),
            ))
            if path:
                body += '\n\n' + _t('matrix_parameter_current_location').format(
                    path='.')
            _help_panel(_t('matrix_training_parameter_title').format(name=title), body)
            continue
        value = raw or default
        if required and not value:
            print(_t('matrix_flow_value_required'))
            continue
        if validator and value:
            try:
                value = validator(value)
            except (OSError, ValueError, TypeError) as exc:
                print(_t('matrix_flow_invalid_value').format(error=format_exception(exc)))
                continue
        return value


def _matrix_existing_file(value):
    candidate = Path(value).expanduser()
    candidate = (PROJECT_ROOT / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return relative_path(candidate)


def _matrix_existing_task(value, *, config_optional=False):
    task = Path(value).expanduser().resolve()
    required = ['bestStatDict.pt', 'paraDict.pt']
    missing = [name for name in required if not (task / name).is_file()]
    if missing:
        raise ValueError(_t('matrix_flow_missing_task_files').format(
            path=task, files=', '.join(missing)))
    return task


def _matrix_choice(title, options, *, default=None, description=None):
    """Render one operation choice in the common bracketed-menu format."""
    print(f"\n--- {title} ---")
    for key, label in options:
        suffix = ' ' + _t('matrix_flow_default') if key == default else ''
        print_menu(f' [{key}] {label}{suffix}')
    print_menu(_t('matrix_prompt_nav') + '\n')
    while True:
        raw = input(_t('matrix_training_parameter_select_prompt')).strip().lower()
        if raw == 'b':
            raise _MatrixBack
        if raw == '?':
            _help_panel(title, description or '\n'.join(f'[{key}] {label}' for key, label in options))
            continue
        if not raw and default is not None:
            return default
        if raw in {key for key, _ in options}:
            return raw
        print(_t('invalid_choice'))


def _matrix_confirm(title, *, default=True):
    print(f"\n--- {title} ---")
    print(_t('matrix_flow_yes_no').format(default='Y' if default else 'N'))
    print_menu(_t('matrix_prompt_nav') + '\n')
    while True:
        answer = input('>> ').strip().lower()
        if answer == 'b':
            raise _MatrixBack
        if answer == '?':
            _help_panel(title, _t('matrix_flow_confirmation_help'))
            continue
        if not answer:
            return default
        if answer in ('y', 'yes'):
            return True
        if answer in ('n', 'no'):
            return False
        print(_t('matrix_flow_yes_no_error'))


def _matrix_command(*arguments):
    from common.configuration import command
    stage = 'predict' if '--evaluate' in arguments else 'train'
    values = list(arguments)
    if '--evaluate' in values:
        values[values.index('--evaluate')] = '--task-dir'
    if '--evaluation-config' in values:
        values[values.index('--evaluation-config')] = '--config'
    return command(stage, ['--engine', 'matrix', *[display_path(value) for value in values]])


def _matrix_print_command(arguments):
    from common.data_evaluation import _print_cli_command
    _print_cli_command(_matrix_command('--lang', get_language(), *arguments, '--yes'))


def _matrix_preview(title, rows):
    print('\n' + '═' * 45)
    print(title)
    print('═' * 45)
    for key, value in rows:
        print(f'{key:<24} : {display_path(value)}')
    print('═' * 45)


def _matrix_finalize_config(cfg):
    """Synchronize dependent flat fields after interactive key-value edits."""
    for key in ('trainFile', 'valFile'):
        _matrix_existing_file(cfg.get(key))
    if cfg.get('testFile'):
        _matrix_existing_file(cfg['testFile'])
    discrete = cfg.get('discreteFile')
    if discrete and str(discrete).lower() != 'none':
        _matrix_existing_file(discrete)
        cfg['discreteMask'], cfg['discreteNumList'] = load_discrete_csv(discrete)
    else:
        cfg['discreteMask'], cfg['discreteNumList'] = [], []
    normalize_kernel_config(cfg)
    if cfg.get('elastic') is not None:
        cfg['lam'], cfg['alpha'] = cfg['elastic']
    cfg['outputDir'] = relative_path(cfg['outputDir'])
    return cfg


def _matrix_validate_edit(cfg, key, value, *, actions=None):
    """Reject unknown or invalid user edits before they enter a task draft."""
    if actions is None:
        actions = _training_parameter_actions()
    if key not in cfg or key.startswith('_') or key not in actions:
        raise KeyError(_t('matrix_flow_unknown_key').format(key=key))
    action = actions[key]
    bool_keys = {'checkpointChunks', 'updateMu', 'updateStd', 'zScoreNorm',
                 'pinOffload', 'wPerFeature', 'votePerComb', 'enableVisualization',
                 'saveNoVisCheckpoints', 'saveProcessCheckpoints', 'saveInitialState'}
    if key in bool_keys:
        if isinstance(value, str) and value.lower() in {'true', 'false'}:
            value = value.lower() == 'true'
        if not isinstance(value, bool):
            raise TypeError(_t('matrix_training_parameter_switch_type'))
    elif action.choices and value not in action.choices:
        raise ValueError(_t('matrix_parameter_optional').format(
            values=' / '.join(map(str, action.choices))))
    if action.nargs == 2:
        if value is not None and (not isinstance(value, (list, tuple)) or len(value) != 2 or
                any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value)):
            raise TypeError(_t('matrix_training_parameter_list_type'))
    elif action.type is int and (isinstance(value, bool) or not isinstance(value, int)):
        raise TypeError(_t('matrix_training_parameter_integer_type'))
    elif action.type is float and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise TypeError(_t('matrix_training_parameter_float_type'))
    if key in {'trainFile', 'valFile', 'testFile', 'discreteFile', 'customKernelFile'} and value:
        _matrix_existing_file(value)
    if key in {'numLM', 'lmChunkSize', 'batchSize', 'gradAccumSteps', 'epoches'} and value <= 0:
        raise ValueError(_t('matrix_flow_positive_integer'))
    if key in {'earlyStopThres', 'checkpointInterval', 'keepLastProcessCheckpoints'} and value < 0:
        raise ValueError(_t('matrix_flow_nonnegative_integer'))
    return value


def _matrix_evaluate_flow(*, task_dir=None, config_path=None,
                          test_file=None, assume_yes=False, show_command=False):
    if task_dir is None:
        task_dir = _matrix_input(_t('matrix_flow_task_directory'),
                                 _t('matrix_flow_enter_task_directory'), path=True,
                                 description=_t('matrix_cli_evaluate_desc'),
                                 validator=lambda value: str(_matrix_existing_task(
                                     value, config_optional=True)))
    task = _matrix_existing_task(task_dir, config_optional=True)
    source = config_path or task / 'paraDict.pt'
    print(_t('matrix_flow_loading_snapshot').format(path=display_path(source)), flush=True)
    cfg = _read_task_snapshot(source, require_training_data=False)
    if test_file is not None:
        cfg['testFile'] = _matrix_existing_file(test_file)
    if not assume_yes:
        cfg['testFile'] = _matrix_input(
            _t('prediction_test_file'), _t('matrix_flow_enter_test_file'),
            default=cfg.get('testFile'), required=True, path=True,
            description=_t('test_file_desc'), validator=_matrix_existing_file)
    if not cfg.get('testFile'):
        raise ValueError(_t('prediction_test_required'))
    output = task / 'evaluations' / dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    if show_command:
        command = ['--evaluate', str(task), '--test-file', cfg['testFile']]
        if config_path:
            command.extend(('--evaluation-config', str(Path(config_path).resolve())))
        _matrix_print_command(command)
    if assume_yes or _matrix_confirm(_t('matrix_flow_confirm_evaluate')):
        return evaluate_existing(task, config_path, evaluation_cfg=cfg, output_dir=output)
    print(_t('matrix_flow_cancelled'))


def _matrix_new_training_flow():
    """Keep the original guided matrix-training sequence intact."""
    engine = FlowEngine(get_workflow(), 'trainFile')
    res = engine.start()
    if not res:
        return
    res['_visual_from_cli'] = False
    normalize_kernel_config(res)
    out_dir = _prepare_output_paths(res)
    trDS, _ = _load_train_val_datasets(res)
    num_cls, class_names = _resolve_class_info(trDS)
    _configure_visualization(res, trDS, num_cls, class_names, out_dir)
    _configure_linux_tmp_cache_interactive(res)
    show_training_command(res)
    if _matrix_confirm(_t('train_confirm')):
        if res.get('elastic') is not None:
            res['lam'], res['alpha'] = res['elastic']
        execute_training(res)


def _matrix_interactive_main():
    
    from common.configuration import guided_json_training
    while True:
        print_heading(_t('train_tool_title'))
        print_menu([
            _t('matrix_train_menu_interactive'),
            ('2', _t('ui_matrix_training_train_from_a_json_configuration')),
            ('3', _t('matrix_original_help_title')),
            _t('menu_lang'), _t('menu_quit'),
        ])
        print()
        try:
            choice = input(_t('choice_prompt')).strip().lower()
            if choice == 'q':
                return 0
            if choice == 'l':
                set_ui_language('cn' if get_language() == 'en' else 'en')
                from common.cli_help import set_language as set_help_language
                set_help_language(get_language())
                set_visual_language(get_language(), TRANS_MAP)
                set_umap_language(get_language(), TRANS_MAP)
            elif choice in {'3', '?'}:
                _show_train_help()
            elif choice == '1':
                _matrix_new_training_flow()
            elif choice == '2':
                guided_json_training('matrix', get_language())
            else:
                print(_t('invalid_choice'))
        except (_MatrixBack, KeyboardInterrupt, EOFError):
            print('\n' + _t('matrix_flow_returned_to_menu'))
        except Exception as exc:
            print(_t('matrix_flow_operation_failed').format(error=(format_exception(exc) if get_language() == 'cn' else f'{type(exc).__name__}: {exc}')), file=sys.stderr)
