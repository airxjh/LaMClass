#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Sequence/image model runtime and task lifecycle.

Responsibilities
----------------
- Construct models, losses and evaluators and execute training epochs.
- Manage logging, precision, checkpoints, caches and final artifact export.
"""

from __future__ import annotations

from common.cli_help import t as _project_message

import ast
import atexit
import contextlib
import copy
import dataclasses
import datetime as dt
import importlib.util
import inspect
import io
import json
import math
import os
import random
import shutil
import signal
import socket
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence, TextIO

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from common.cli_help import resolve_input_path, format_exception, terminal_time, language as get_language
from common.output_paths import default_stage_output

from common.data_evaluation import (
    DataPipeline,
    DatasetBundle,
    EvaluationError,
    EvaluationResult,
    PredictionBundle,
    atomic_json,
    atomic_torch_save,
    atomic_write_bytes,
    collate_canonical,
    fmax_sweep,
    json_safe,
    multilabel_metrics,
    sha256_file,
    single_label_metrics,
    t as _t,
)


# ==========================
# Model, training, and runtime field specifications
#
# Extend the shared configuration registry with model-route, loss, optimizer,
# scheduler, precision, checkpoint, and output parameters.
# ==========================
def model_training_field_specs(field_spec: Any) -> dict[str, Any]:
    FieldSpec = field_spec
    return {
        spec.path: spec
        for spec in [
            FieldSpec(
                "model.common.activation",
                "choice",
                "config_module_landmark_response_activation",
                ("identity", "sigmoid", "softmax", "topk", "topk_softmax", "custom"),
            ),
            FieldSpec(
                "model.common.activation_dim",
                "choice",
                "train_model_training_field_specs_landmark_activation_normalization_dimension",
                ("LM", "L"),
            ),
            FieldSpec(
                "model.common.pool",
                "choice",
                "train_model_training_field_specs_landmark_pooling_method",
                ("mean", "sum", "max"),
            ),
            FieldSpec(
                "model.common.top_k",
                "int_or_null",
                "train_model_training_field_specs_number_landmarks_retained_by_topk_topk_softmax",
                minimum=1,
            ),
            FieldSpec(
                "model.common.dropout",
                "float",
                "train_model_training_field_specs_landmark_layer_dropout_probability",
                minimum=0.0,
                maximum=1.0,
            ),
            FieldSpec(
                "model.common.score_impl",
                "choice",
                "train_model_training_field_specs_landmark_score_implementation",
                ("broadcast", "matmul"),
            ),
            FieldSpec(
                "model.common.use_w",
                "bool",
                "train_model_training_field_specs_whether_learnable_weight_w_enabled_landmark_similarity",
            ),
            FieldSpec(
                "model.common.w_per_feature",
                "bool",
                "train_model_training_field_specs_when_w_enabled_whether_learn_one_weight",
            ),
            FieldSpec(
                "model.cnn.norm", "choice", "train_model_training_field_specs_cnn_stage_normalization", ("none", "batch")
            ),
            FieldSpec(
                "model.cnn.lift_type",
                "choice",
                "train_model_training_field_specs_bf_input_lifting_method",
                ("monotonic", "linear_reshape", "custom"),
            ),
            FieldSpec(
                "model.cnn.lift_dim",
                "int_or_null",
                "train_model_training_field_specs_bf_input_lifting_width_leave_empty_model",
                minimum=1,
            ),
            FieldSpec(
                "model.cnn.positional_encoding",
                "choice",
                "train_model_training_field_specs_cnn_position_encoding",
                ("none", "sinusoidal", "learnable", "custom"),
            ),
            FieldSpec(
                "model.cnn.pos_max_len",
                "int_or_null",
                "train_model_training_field_specs_maximum_positional_encoding_length_leave_empty_model",
                minimum=1,
            ),
            FieldSpec(
                "model.cnn.share_landmark_head",
                "bool",
                "train_model_training_field_specs_whether_cnn_scales_share_landmark_head",
            ),
            FieldSpec(
                "model.cnn.evidence_reduce",
                "choice",
                "train_model_training_field_specs_multiscale_evidence_aggregation",
                ("mean", "sum", "max"),
            ),
            FieldSpec(
                "model.cnn.scale_balanced", "bool", "train_model_training_field_specs_whether_reassign_readout_applies_scale_balancing"
            ),
            FieldSpec(
                "model.attention.use_all_layers",
                "bool",
                "train_model_training_field_specs_whether_summarize_output_all_attention_layers",
            ),
            FieldSpec(
                "model.attention.norm_first", "bool", "train_model_training_field_specs_whether_transformer_uses_pre_norm"
            ),
            FieldSpec(
                "model.attention.patch_size",
                "int_or_pair",
                "train_model_training_field_specs_bchw_patch_size_enter_integer_json_list",
                minimum=1,
            ),
            FieldSpec(
                "model.attention.patch_stride",
                "int_or_pair_or_null",
                "train_model_training_field_specs_bchw_patch_step_size_leave_empty_same",
                minimum=1,
            ),
            FieldSpec(
                "model.attention.patch_padding",
                "int_or_pair",
                "field_patch_padding",
                minimum=0,
            ),
            FieldSpec(
                "model.attention.patch_dilation",
                "int_or_pair",
                "field_patch_dilation",
                minimum=1,
            ),
            FieldSpec(
                "model.attention.lift_type",
                "choice",
                "train_model_training_field_specs_native_bf_input_lifting_method",
                ("monotonic", "linear_reshape", "custom"),
            ),
            FieldSpec(
                "model.attention.lift_dim",
                "int_or_null",
                "train_model_training_field_specs_native_bf_input_lifting_width_leave_empty",
                minimum=1,
            ),
            FieldSpec(
                "model.attention.positional_encoding",
                "choice",
                "train_model_training_field_specs_attention_position_encoding",
                ("none", "sinusoidal", "learnable", "custom"),
            ),
            FieldSpec(
                "model.attention.pos_max_len",
                "int_or_null",
                "train_model_training_field_specs_maximum_positional_encoding_length_leave_empty_model",
                minimum=1,
            ),
            FieldSpec(
                "model.attention.share_landmark_head",
                "bool",
                "train_model_training_field_specs_whether_attention_layers_share_landmark_head",
            ),
            FieldSpec(
                "model.attention.evidence_reduce",
                "choice",
                "train_model_training_field_specs_multi_layer_evidence_aggregation",
                ("mean", "sum", "max"),
            ),
            FieldSpec(
                "model.attention.scale_balanced",
                "bool",
                "train_model_training_field_specs_whether_reassign_readout_applies_scale_balancing",
            ),
            FieldSpec(
                "model.attention.external_scalar.encoder_type",
                "choice",
                "train_model_training_field_specs_external_scalar_encoder_type",
                (
                    "shared_linear",
                    "shared_res_mlp",
                    "shared_piecewise",
                    "shared_basis",
                    "shared_rbf",
                ),
            ),
            FieldSpec(
                "model.attention.external_scalar.output_dim",
                "int",
                "train_model_training_field_specs_external_scalar_encoded_output_dimension",
                minimum=1,
            ),
            FieldSpec(
                "model.attention.external_scalar.hidden_dim",
                "int",
                "train_model_training_field_specs_external_scalar_encoder_hidden_dimension",
                minimum=1,
            ),
            FieldSpec(
                "model.attention.external_scalar.num_basis",
                "int",
                "train_model_training_field_specs_number_basis_functions_basis_rbf_encoding",
                minimum=1,
            ),
            FieldSpec(
                "model.attention.external_scalar.value_min",
                "float_or_null",
                "train_model_training_field_specs_specify_scalar_minimum_manually_leave_blank_fit",
            ),
            FieldSpec(
                "model.attention.external_scalar.value_max",
                "float_or_null",
                "train_model_training_field_specs_specify_maximum_scalar_value_manually_leave_empty",
            ),
            FieldSpec(
                "model.attention.external_scalar.clip_quantile",
                "float",
                "train_model_training_field_specs_clipping_quantile_when_fitting_scalar_range_train",
                minimum=0.5,
                maximum=1.0,
            ),
            FieldSpec(
                "model.direct_landmark.w_init", "float", "train_model_training_field_specs_initial_value_direct_landmark_weight_w"
            ),
            FieldSpec(
                "model.direct_landmark.eps",
                "float",
                "train_model_training_field_specs_direct_landmark_numeric_stability_term",
                minimum=0.0,
            ),
            FieldSpec(
                "loss.class_weight.mode",
                "choice",
                "train_model_training_field_specs_source_single_label_class_weights",
                ("auto", "manual"),
            ),
            FieldSpec(
                "loss.class_weight.values", "float_list_or_null", "train_model_training_field_specs_manually_specified_single_label_class_weights"
            ),
            FieldSpec(
                "loss.pos_weight.mode",
                "choice",
                "train_model_training_field_specs_source_multi_label_positive_class_weights",
                ("auto", "manual"),
            ),
            FieldSpec(
                "loss.pos_weight.values", "float_list_or_null", "train_model_training_field_specs_manually_specified_multi_label_pos_weight"
            ),
            FieldSpec("loss.asl.gamma_pos", "float", "train_model_training_field_specs_asl_positive_class_focus_parameter", minimum=0.0),
            FieldSpec("loss.asl.gamma_neg", "float", "train_model_training_field_specs_asl_negative_class_focus_parameter", minimum=0.0),
            FieldSpec(
                "loss.asl.clip", "float", "train_model_training_field_specs_asl_negative_class_probability_truncation", minimum=0.0, maximum=1.0
            ),
            FieldSpec("loss.asl.eps", "float", "train_model_training_field_specs_asl_numeric_stability_term", minimum=0.0),
            FieldSpec("loss.asl.reduction", "choice", "train_model_training_field_specs_asl_reduction_method", ("mean", "sum")),
            FieldSpec(
                "loss.asl.disable_torch_grad_focal_loss",
                "bool",
                "train_model_training_field_specs_whether_stop_gradient_when_calculating_asl_focus",
            ),
            FieldSpec(
                "loss.landmark_diversity.enabled",
                "bool",
                "train_model_training_field_specs_whether_not_landmark_diversity_regularization_enabled",
            ),
            FieldSpec(
                "loss.landmark_diversity.absolute",
                "bool",
                "train_model_training_field_specs_whether_diversity_regularization_uses_absolute_similari",
            ),
            FieldSpec("optimizer.betas", "float_list", "train_model_training_field_specs_two_beta_parameters_adam_adamw"),
            FieldSpec("optimizer.eps", "float", "train_model_training_field_specs_optimizer_numeric_stability_term", minimum=0.0),
            FieldSpec("optimizer.momentum", "float", "train_model_training_field_specs_sgd_rmsprop_momentum", minimum=0.0),
            FieldSpec("optimizer.amsgrad", "bool", "train_model_training_field_specs_whether_adam_adamw_has_amsgrad_enabled"),
            FieldSpec(
                "optimizer.parameter_groups",
                "mapping_list",
                "train_model_training_field_specs_optional_parameter_groups_each_group_uses_prefixes",
            ),
            FieldSpec(
                "optimizer.exclude_bias_norm_from_weight_decay",
                "bool",
                "train_model_training_field_specs_whether_exclude_weight_decay_bias_normalization_paramet",
            ),
            FieldSpec(
                "scheduler.step_size", "int", "train_model_training_field_specs_steplr_learning_rate_decay_interval", minimum=1
            ),
            FieldSpec("scheduler.gamma", "float", "train_model_training_field_specs_scheduler_learning_rate_multiplier", minimum=0.0),
            FieldSpec("scheduler.milestones", "int_list", "train_model_training_field_specs_multisteplr_decay_epoch_list"),
            FieldSpec(
                "scheduler.t_max",
                "int_or_null",
                "train_model_training_field_specs_cosineannealinglr_period_use_maximum_epochs_when_left",
                minimum=1,
            ),
            FieldSpec(
                "scheduler.eta_min",
                "float",
                "train_model_training_field_specs_cosineannealinglr_minimum_learning_rate",
                minimum=0.0,
            ),
            FieldSpec(
                "scheduler.factor",
                "float",
                "train_model_training_field_specs_reducelronplateau_learning_rate_multiplier",
                minimum=0.0,
                maximum=1.0,
            ),
            FieldSpec(
                "scheduler.patience", "int", "train_model_training_field_specs_reducelronplateau_patience_epochs", minimum=0
            ),
            FieldSpec(
                "scheduler.monitor", "str", "train_model_training_field_specs_validation_metrics_monitored_by_reducelronplateau"
            ),
            FieldSpec(
                "training.gradient_clip_norm",
                "float_or_null",
                "train_model_training_field_specs_gradient_clipping_norm_leave_empty_disable",
                minimum=0.0,
            ),
            FieldSpec(
                "training.early_stopping.enabled", "bool", "train_model_training_field_specs_whether_early_stop_enabled"
            ),
            FieldSpec(
                "training.early_stopping.min_delta",
                "float",
                "train_model_training_field_specs_early_stop_determines_minimum_change_required_improveme",
                minimum=0.0,
            ),
            FieldSpec(
                "runtime.pin_memory", "bool", "train_model_training_field_specs_whether_dataloader_has_pinned_memory_enabled"
            ),
            FieldSpec(
                "runtime.persistent_workers",
                "bool",
                "train_model_training_field_specs_whether_dataloader_workers_persist_across_epochs",
            ),
            FieldSpec(
                "runtime.prefetch_factor",
                "int",
                "train_model_training_field_specs_number_prefetch_batches_per_dataloader_worker",
                minimum=1,
            ),
            FieldSpec("runtime.compile.backend", "str", "train_model_training_field_specs_torch_compile_backend"),
            FieldSpec(
                "runtime.compile.compile_mode",
                "choice",
                "train_model_training_field_specs_torch_compile_optimization_mode",
                ("default", "reduce-overhead", "max-autotune"),
            ),
            FieldSpec(
                "runtime.compile.fullgraph", "bool", "train_model_training_field_specs_whether_torch_compile_requires_full_graph_capture"
            ),
            FieldSpec(
                "runtime.compile.dynamic", "bool", "train_model_training_field_specs_whether_torch_compile_supports_dynamic_shapes"
            ),
            FieldSpec(
                "runtime.linux_cache.enabled",
                "bool",
                "train_model_training_field_specs_whether_use_linux_dev_shm_temporary_cache",
            ),
            FieldSpec(
                "runtime.linux_cache.min_free_ratio",
                "float",
                "train_model_training_field_specs_minimum_free_space_ratio_reserve_dev_shm",
                minimum=0.0,
                maximum=1.0,
            ),
            FieldSpec(
                "runtime.linux_cache.min_free_gb",
                "float",
                "train_model_training_field_specs_minimum_free_space_gb_reserve_dev_shm",
                minimum=0.0,
            ),
            FieldSpec(
                "evaluation.threshold.grid_start",
                "float",
                "train_model_training_field_specs_validation_global_threshold_search_start_point",
                minimum=0.0,
                maximum=1.0,
            ),
            FieldSpec(
                "evaluation.threshold.grid_end",
                "float",
                "train_model_training_field_specs_validation_global_threshold_search_endpoint",
                minimum=0.0,
                maximum=1.0,
            ),
            FieldSpec(
                "evaluation.threshold.grid_step",
                "float",
                "train_model_training_field_specs_validation_global_threshold_search_step_size",
                minimum=1e-12,
                maximum=1.0,
            ),
            FieldSpec(
                "output.checkpoint_epochs",
                "int_list_allow_empty",
                "train_model_training_field_specs_epochs_at_which_save_additional_checkpoints",
            ),
            FieldSpec(
                "output.keep_last_process_checkpoints",
                "int",
                "train_model_training_field_specs_maximum_number_recent_process_checkpoints_keep_0",
                minimum=0,
            ),
        ]
    }

# ==========================
# Unified model forwarding and evaluation prediction
#
# Normalize device transfer and optional model extras so training, Validation,
# Test and threshold calibration share one forward path.
# ==========================
def _autocast(device: torch.device, enabled: bool | torch.dtype):
    if not enabled:
        return torch.autocast(device_type=device.type, enabled=False)
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=enabled if isinstance(enabled, torch.dtype) else torch.float16)
    return torch.autocast(device_type=device.type, enabled=False)


def _cpu_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {str(key): _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cpu_tree(item) for item in value]
    return value


def model_forward_with_extras(
    model: nn.Module,
    batch: Mapping[str, Any],
    device: torch.device,
    amp: bool,
    forward_options: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, Any | None]:
    x = batch["x"].to(device=device, dtype=torch.float32, non_blocking=True)
    mask = batch.get("mask")
    if mask is not None:
        mask = mask.to(device=device, dtype=torch.bool, non_blocking=True)
    with _autocast(device, amp):
        kwargs = dict(forward_options or {})
        if mask is not None:
            kwargs["mask"] = mask
        output = model(x, **kwargs)
    extras = output[1] if isinstance(output, tuple) and len(output) >= 2 else None
    logits = output[0] if isinstance(output, tuple) else output
    if logits.ndim != 2:
        raise EvaluationError(_t("train_model_forward_with_extras_model_output_must_b_c_actual", p0=f'{tuple(logits.shape)}'))
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError(_t("train_model_forward_with_extras_evaluation_logits_contain_nan_inf"))
    return logits, extras


def model_forward(
    model: nn.Module, batch: Mapping[str, Any], device: torch.device, amp: bool
) -> torch.Tensor:
    return model_forward_with_extras(model, batch, device, amp)[0]


class EvaluationEngine:
    """Run split evaluation and calculate metrics from in-memory predictions.

    Parameters
    ----------
    config : mapping
        Frozen task configuration, including metrics and threshold policy.
    label_names : sequence of str
        Class names in the exact model-output order.
    task_type : {'single_label', 'multi_label'}
        Determines probability conversion, target dtype, and valid metrics.

    Notes
    -----
    The engine never searches a threshold on Test. Validation calibration is
    exposed separately, and Test-side Fmax remains reporting-only metadata.
    """

    def __init__(
        self, config: Mapping[str, Any], label_names: Sequence[str], task_type: str
    ):
        self.config = config
        self.label_names = tuple(label_names)
        self.task_type = task_type
        self.selected = list(config["evaluation"].get("metrics") or [])
        if not self.selected:
            self.selected = (
                ["accuracy", "macro_f1", "mcc"]
                if task_type == "single_label"
                else ["macro_auc", "macro_ap", "macro_f1", "micro_f1", "fmax"]
            )

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        loader: Any,
        criterion: nn.Module | None,
        device: torch.device,
        *,
        split: str,
        amp: bool = False,
        threshold: float | None = None,
        capture_extras: bool = False,
        forward_options: Mapping[str, Any] | None = None,
        progress: bool = True,
    ) -> EvaluationResult:
        if loader is None:
            raise EvaluationError(_t("train_evaluate_loader_does_not_exist", p0=f'{split}'))
        started = time.monotonic()
        if progress:
            print(_t("train_evaluate_evaluation_start_processing_data", p0=_t('data_split_' + {'validation': 'val'}.get(split, split)) if get_language() == 'cn' and split in {'train', 'validation', 'val', 'test'} else f'{split}'), flush=True)
        model.eval()
        logits_all, target_all, ids, extras_all = [], [], [], []
        loss_total, sample_total = 0.0, 0
        for batch in loader:
            logits, extras = model_forward_with_extras(
                model, batch, device, amp, forward_options if capture_extras else None
            )
            if capture_extras:
                extras_all.append(_cpu_tree(extras))
            logits_cpu = logits.float().cpu()
            logits_all.append(logits_cpu)
            ids.extend(
                batch.get(
                    "sample_id",
                    list(range(sample_total, sample_total + logits.shape[0])),
                )
            )
            if "y" in batch:
                y = batch["y"].to(
                    device=device,
                    dtype=torch.long
                    if self.task_type == "single_label"
                    else torch.float32,
                )
                target_all.append(y.cpu())
                if criterion is not None:
                    loss = criterion(logits.float(), y)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError(_t("train_evaluate_loss_contains_nan_inf", p0=f'{split}'))
                    batch_n = int(y.shape[0])
                    loss_total += (
                        float(loss)
                        if getattr(criterion, "reduction", "mean") == "sum"
                        else float(loss) * batch_n
                    )
                    sample_total += batch_n
        logits_tensor = torch.cat(logits_all)
        probability = (
            torch.softmax(logits_tensor, 1)
            if self.task_type == "single_label"
            else torch.sigmoid(logits_tensor)
        )
        target = torch.cat(target_all) if target_all else None
        bundle = PredictionBundle(
            split,
            target,
            logits_tensor,
            probability,
            ids,
            self.label_names,
            extras_all if capture_extras else None,
        )
        metrics: dict[str, Any] = {}
        if target is not None:
            if self.task_type == "single_label":
                metrics = single_label_metrics(
                    target, probability, self.label_names, self.selected
                )
            else:
                threshold = float(
                    self.config["evaluation"]["threshold"].get("value", 0.5)
                    if threshold is None
                    else threshold
                )
                metrics = multilabel_metrics(
                    target,
                    probability,
                    threshold,
                    self.label_names,
                    self.selected,
                    self.config["evaluation"]["threshold"],
                )
                if split == "test" and isinstance(metrics.get("fmax_details"), dict):
                    metrics["fmax_details"]["threshold_reporting_only"] = True
                    metrics["fmax_details"]["used_for_selection"] = False
        loss_value = math.nan if sample_total == 0 else loss_total / sample_total
        result = EvaluationResult(split, loss_value, metrics, bundle)
        if progress:
            print(
                _t("train_evaluate_evaluation_complete_samples_s", p0=_t('data_split_' + {'validation': 'val'}.get(split, split)) if get_language() == 'cn' and split in {'train', 'validation', 'val', 'test'} else f'{split}', p1=f'{len(bundle.sample_ids)}', p2=f'{time.monotonic() - started:.1f}'),
                flush=True,
            )
        return result

    def calibrate_validation_threshold(
        self, predictions: PredictionBundle
    ) -> dict[str, Any]:
        if self.task_type != "multi_label":
            raise EvaluationError(_t("train_calibrate_validation_threshold_threshold_calibration_only_available_multi_label"))
        if predictions.split not in {"validation", "val"}:
            raise EvaluationError(_t("train_calibrate_validation_threshold_threshold_selection_accept_validation_forecast_objects"))
        if predictions.target is None:
            raise EvaluationError(_t("train_calibrate_validation_threshold_validation_threshold_calibration_requires_labels"))
        grid = self.config["evaluation"]["threshold"]
        result = fmax_sweep(
            predictions.target,
            predictions.probability,
            float(grid.get("grid_start", 0.0)),
            float(grid.get("grid_end", 1.0)),
            float(grid.get("grid_step", 0.01)),
            greater_equal=True,
        )
        if not result["available"]:
            raise EvaluationError(_t("train_calibrate_validation_threshold_unable_calibrate_threshold", p0=f"{result.get('reason')}"))
        return {
            "mode": "validation_global",
            "value": result["threshold"],
            "validation_fmax": result["fmax"],
            "sample_precision": result["precision"],
            "sample_recall": result["recall"],
            "test_used_for_selection": False,
        }


# ==========================
# Reproducible random-number state
#
# Capture and restore Python, PyTorch CPU/CUDA/XPU, and optional NumPy RNG states
# so epoch retries follow the same sampling and optimization sequence.
# ==========================
def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if _xpu_is_available():
        state["torch_xpu"] = torch.xpu.get_rng_state_all()
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except Exception:
        pass
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if "torch_xpu" in state and _xpu_is_available():
        torch.xpu.set_rng_state_all(state["torch_xpu"])
    if "numpy" in state:
        try:
            import numpy as np

            np.random.set_state(state["numpy"])
        except Exception:
            pass


# ==========================
# Model adaptation and shared training structures
#
# Import the fixed model module, audit optional custom components, and define
# runtime containers used by model construction and precision management.
# ==========================
class ModelTrainingError(RuntimeError):
    """Raised when model construction or training cannot continue safely."""

    pass


@dataclasses.dataclass
class ModelBundle:
    """Hold a constructed model and its reproducible structural metadata.

    Attributes
    ----------
    model : nn.Module
        Ready-to-run model instance.
    metadata : dict
        Resolved route, dimensions, parameter counts, and structural choices.
    repo_module : module
        Dynamically imported fixed model module used to build the instance.
    """

    model: nn.Module
    metadata: dict[str, Any]
    repo_module: Any


@dataclasses.dataclass
class PrecisionState:
    """Describe the active numeric precision and fallback state.

    Attributes
    ----------
    requested, active : str
        Requested policy and the precision mode currently in use.
    amp_enabled, tf32_enabled : bool
        Runtime flags for autocast/scaling and TF32 kernels.
    fallback_reason : str or None
        Explanation recorded when execution falls back to a safer mode.
    """

    requested: str
    active: str
    amp_enabled: bool
    tf32_enabled: bool
    fallback_reason: str | None = None

    @property
    def autocast(self):
        return torch.bfloat16 if self.active == "amp_bf16" else self.amp_enabled


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if _xpu_is_available():
        torch.xpu.manual_seed_all(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass


def resolve_model_path(path: str | os.PathLike[str]) -> Path:
    """Resolve the model source while preserving saved task configuration hashes."""
    source = Path(path).resolve()
    previous_builtin = source.name == 'sequence.py' and source.parent.name == 'models' and source.parent.parent.name == 'code'
    if not source.is_file() and (source.name in {'repo.py', 'repo4_10.py'} or previous_builtin):
        merged = Path(__file__).resolve().parent / 'models' / 'sequence.py'
        if merged.is_file():
            return merged
    return source


def import_repo(path: str | os.PathLike[str]) -> Any:
    source = resolve_model_path(path)
    if not source.is_file():
        raise FileNotFoundError(_t("train_import_repo_missing_fixed_model_file", p0=f'{source}'))
    spec = importlib.util.spec_from_file_location(
        f"repo4_10_runtime_{abs(hash(str(source)))}", source
    )
    if spec is None or spec.loader is None:
        raise ImportError(_t("train_import_repo_unable_create_model_import_spec", p0=f'{source}'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    required = [
        "HierarchicalCNNLandMarkClassifier",
        "HierarchicalAttentionLandMarkClassifier",
        "LandMarkLayer3D",
        "LandMarkLayer4D",
    ]
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise ImportError(_t("train_model_module_missing_class", p0=f'{missing}'))
    return module


def audit_custom_file(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    source = Path(path).resolve()
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    rows = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if isinstance(node, ast.ClassDef):
                init = next(
                    (
                        x
                        for x in node.body
                        if isinstance(x, ast.FunctionDef) and x.name == "__init__"
                    ),
                    None,
                )
                signature = ast.unparse(init.args) if init else ""
                kind = "class"
            else:
                signature = ast.unparse(node.args)
                kind = "function"
            rows.append(
                {
                    "symbol": node.name,
                    "kind": kind,
                    "signature": signature,
                    "line": node.lineno,
                }
            )
    return rows


def load_custom(
    specification: Mapping[str, Any] | None,
    *,
    expected: str = "callable",
    instantiate_class: bool = True,
) -> Any:
    if not specification:
        return None
    path = Path(str(specification.get("file", ""))).resolve()
    symbol = str(specification.get("symbol", ""))
    kwargs = dict(specification.get("kwargs") or {})
    candidates = audit_custom_file(path)
    if not any(item["symbol"] == symbol for item in candidates):
        raise ModelTrainingError(
            _t("train_load_custom_there_no_symbol_custom_file_available", p0=f'{symbol!r}', p1=f"{[x['symbol'] for x in candidates]}")
        )
    module_spec = importlib.util.spec_from_file_location(
        f"custom_{path.stem}_{abs(hash(str(path)))}", path
    )
    if module_spec is None or module_spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    value = getattr(module, symbol)
    if inspect.isclass(value):
        if instantiate_class:
            value = value(**kwargs)
    elif kwargs:

        def wrapped(*args: Any, **call_kwargs: Any) -> Any:
            return value(*args, **kwargs, **call_kwargs)

        value = wrapped
    if expected == "module" and not isinstance(value, nn.Module):
        raise ModelTrainingError(_t("train_load_custom_must_instantiated_as_nn_module", p0=f'{symbol}'))
    if not callable(value):
        raise ModelTrainingError(_t("train_load_custom_not_callable", p0=f'{symbol}'))
    return value


# ==========================
# Input adapters and multi-label loss components
#
# Convert raw BF scalars for the external Attention route and implement losses
# that are intentionally kept outside the fixed core model file.
# ==========================
class SharedScalarFloatEncoder(nn.Module):
    """Encode each scalar with one shared continuous-value encoder.

    Parameters
    ----------
    out_dim : int
        Embedding width produced for every scalar input feature.
    encoder_type : str
        Encoding family selected by the validated configuration.
    hidden_dim : int
        Hidden width used by learnable encoder variants.
    num_basis : int
        Number of basis functions for basis/RBF encoders.
    value_min, value_max : float
        Scalar range fitted from Train only or supplied explicitly.

    Input and output
    ----------------
    ``x`` has shape B x F and the returned tensor has shape B x F x out_dim.
    The same encoder parameters are shared across feature positions.
    """

    def __init__(
        self,
        out_dim: int,
        encoder_type: str,
        hidden_dim: int,
        num_basis: int,
        value_min: float,
        value_max: float,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.encoder_type = str(encoder_type).lower()
        self.num_basis = int(num_basis)
        self.value_min = float(value_min)
        self.value_max = max(float(value_max), self.value_min + 1e-6)
        if self.encoder_type in {"shared_linear", "linear"}:
            self.encoder = nn.Linear(1, self.out_dim)
        elif self.encoder_type in {"shared_res_mlp", "res_mlp"}:
            self.base = nn.Linear(1, self.out_dim)
            self.mlp = nn.Sequential(
                nn.Linear(1, int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), self.out_dim),
            )
            self.res_scale = nn.Parameter(torch.tensor(0.1))
        elif self.encoder_type in {"shared_piecewise", "piecewise"}:
            self.register_buffer("knots", torch.linspace(0, 1, self.num_basis))
            self.bias = nn.Parameter(torch.zeros(self.out_dim))
            self.base_slope_raw = nn.Parameter(torch.zeros(self.out_dim))
            self.delta_slope_raw = nn.Parameter(
                torch.zeros(self.num_basis, self.out_dim)
            )
        elif self.encoder_type in {"shared_basis", "basis"}:
            self.basis_linear = nn.Linear(8, self.out_dim)
        elif self.encoder_type in {"shared_rbf", "rbf"}:
            self.register_buffer("centers", torch.linspace(0, 1, self.num_basis))
            self.register_buffer(
                "sigma", torch.tensor(1.0 / max(1, self.num_basis - 1))
            )
            self.rbf_linear = nn.Linear(self.num_basis, self.out_dim)
        else:
            raise ModelTrainingError(_t("train_init_external_scalar_encoder_not_supported", p0=f'{encoder_type}'))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.value_min) / (self.value_max - self.value_min)).clamp(0, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(_t("train_forward_external_scalar_encoder_only_accepts_bf"))
        x1 = x.unsqueeze(-1)
        if self.encoder_type in {"shared_linear", "linear"}:
            return self.encoder(x1)
        if self.encoder_type in {"shared_res_mlp", "res_mlp"}:
            return self.base(x1) + self.res_scale * self.mlp(x1)
        x01 = self._norm(x1)
        if self.encoder_type in {"shared_piecewise", "piecewise"}:
            relu = torch.relu(x01 - self.knots.to(x).view(1, 1, -1))
            return (
                self.bias.to(x).view(1, 1, -1)
                + x01 * (F.softplus(self.base_slope_raw).to(x) + 1e-8).view(1, 1, -1)
                + torch.einsum(
                    "bfk,kd->bfd", relu, F.softplus(self.delta_slope_raw).to(x) + 1e-8
                )
            )
        if self.encoder_type in {"shared_basis", "basis"}:
            eps = 1e-6
            basis = torch.cat(
                [
                    x01,
                    x01.square(),
                    torch.sqrt(x01 + eps),
                    torch.log1p(x01),
                    torch.sigmoid(6 * (x01 - 0.5)),
                    torch.tanh(3 * (x01 - 0.5)),
                    torch.sin(math.pi * x01),
                    torch.cos(math.pi * x01),
                ],
                -1,
            )
            return self.basis_linear(basis)
        centers = self.centers.to(x).view(1, 1, -1)
        basis = torch.exp(
            -0.5 * ((x01 - centers) / self.sigma.to(x).clamp_min(1e-4)).square()
        )
        return self.rbf_linear(basis)


class ExternalLiftAttentionWrapper(nn.Module):
    """Compose an external scalar encoder with the Attention–Landmark model.

    Parameters
    ----------
    scalar_encoder : nn.Module
        Module mapping B x F values to B x F x D tokens.
    attention_model : nn.Module
        Fixed-model Attention classifier consuming the encoded token tensor.
    """

    def __init__(self, scalar_encoder: nn.Module, attention_model: nn.Module):
        super().__init__()
        self.scalar_encoder = scalar_encoder
        self.attention_model = attention_model

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, **kwargs: Any
    ) -> Any:
        return self.attention_model(self.scalar_encoder(x), mask=mask, **kwargs)


class AsymmetricLossMultiLabel(nn.Module):
    """Multi-label Asymmetric Loss operating directly on logits.

    Parameters
    ----------
    gamma_pos, gamma_neg : float
        Positive- and negative-class focusing exponents.
    clip : float
        Optional probability shift applied to negative predictions.
    eps : float
        Numerical stability constant for logarithms.
    reduction : {'mean', 'sum', 'none'}
        Reduction applied to the element-wise loss.
    disable_torch_grad_focal_loss : bool
        Stop gradients through the focal weighting term when enabled.
    """

    def __init__(
        self,
        gamma_pos: float = 1,
        gamma_neg: float = 4,
        clip: float = 0.05,
        eps: float = 1e-8,
        reduction: str = "mean",
        disable_torch_grad_focal_loss: bool = True,
    ):
        super().__init__()
        self.gamma_pos, self.gamma_neg = float(gamma_pos), float(gamma_neg)
        self.clip, self.eps, self.reduction = float(clip), float(eps), str(reduction)
        self.disable = bool(disable_torch_grad_focal_loss)
        if self.reduction not in {"mean", "sum"}:
            raise ValueError(_t("train_init_training_asl_reduction_must_mean_sum"))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.to(logits)
        pos = torch.sigmoid(logits)
        neg = 1.0 - pos
        if self.clip > 0:
            neg = (neg + self.clip).clamp(max=1.0)
        loss = target * torch.log(pos.clamp_min(self.eps)) + (1 - target) * torch.log(
            neg.clamp_min(self.eps)
        )
        if self.gamma_pos > 0 or self.gamma_neg > 0:
            context = torch.no_grad() if self.disable else contextlib.nullcontext()
            with context:
                pt = pos * target + neg * (1 - target)
                gamma = self.gamma_pos * target + self.gamma_neg * (1 - target)
                weight = (1 - pt).pow(gamma)
            loss = loss * weight
        loss = -loss
        return loss.mean() if self.reduction == "mean" else loss.sum()


def _scalar_range(
    bundle: DatasetBundle, config: Mapping[str, Any]
) -> tuple[float, float]:
    cfg = config["model"]["attention"]["external_scalar"]
    vmin, vmax = cfg.get("value_min"), cfg.get("value_max")
    if vmin is not None and vmax is not None:
        return float(vmin), float(vmax)
    try:
        values = torch.as_tensor(bundle.train.x, dtype=torch.float32).flatten()
    except Exception as exc:
        raise ModelTrainingError(_t("train_scalar_range_external_scalar_requires_aggregatable_bf_training_data")) from exc
    if values.numel() > 1_000_000:
        values = values[torch.linspace(0, values.numel() - 1, 1_000_000).long()]
    minimum = float(values.min()) if vmin is None else float(vmin)
    maximum = (
        float(torch.quantile(values, float(cfg.get("clip_quantile", 0.995))))
        if vmax is None
        else float(vmax)
    )
    return minimum, max(maximum, minimum + 1e-6)


# ==========================
# Model construction and task losses
#
# Translate each validated route into the exact constructor contract exposed
# by repo.py, then build the task-appropriate criterion.
# ==========================
class ModelFactory:
    """Construct one repo.py model from a validated task configuration.

    Parameters
    ----------
    config : mapping
        Frozen task configuration with one selected model route.
    bundle : DatasetBundle
        Canonical dataset metadata providing input and label dimensions.

    Returns
    -------
    ModelBundle
        ``build`` returns the model, resolved metadata, and imported module.

    Notes
    -----
    Route-specific arguments are isolated. CNN, Attention, and direct
    LandMark parameters are never merged across model constructors.
    """

    def __init__(self, config: Mapping[str, Any], bundle: DatasetBundle):
        self.config, self.bundle = config, bundle

    def build(self) -> ModelBundle:
        repo = import_repo(Path(__file__).resolve().parents[1] / "models" / "sequence.py")
        spec, labels = self.bundle.input_spec, self.bundle.label_spec
        model_cfg = self.config["model"]
        common_cfg = model_cfg["common"]
        model_type = model_cfg["type"]
        metadata: dict[str, Any] = {
            "model_type": model_type,
            "input_spec": dataclasses.asdict(spec),
            "num_classes": labels.num_classes,
        }
        if model_type == "cnn":
            cfg = model_cfg["cnn"]
            activation = (
                load_custom(cfg.get("custom_activation")) or common_cfg["activation"]
            )
            kwargs = {
                "dimIn": spec.dim_in,
                "numCls": labels.num_classes,
                "channelList": cfg["channels"],
                "filterSizeList": cfg["kernel_sizes"],
                "strideList": cfg["strides"],
                "lmDim": common_cfg["lm_dim"],
                "LMNum": common_cfg["lm_num"],
                "inputFormat": spec.input_format,
                "shareLMHead": cfg["share_landmark_head"],
                "kernel": common_cfg["kernel"],
                "actFunc": activation,
                "actDim": common_cfg["activation_dim"],
                "readout": cfg["readout"],
                "evidenceReduce": cfg["evidence_reduce"],
                "scaleBalanced": cfg["scale_balanced"],
                "pool": common_cfg["pool"],
                "dropout": common_cfg["dropout"],
                "useW": common_cfg["use_w"],
                "wPerFeature": common_cfg["w_per_feature"],
                "topK": common_cfg["top_k"],
                "norm": cfg["norm"],
                "liftType": cfg["lift_type"],
                "liftDim": cfg["lift_dim"],
                "posEncType": cfg["positional_encoding"],
                "posMaxLen": cfg["pos_max_len"],
                "customLift": load_custom(cfg.get("custom_lift")),
                "customPosEnc": load_custom(cfg.get("custom_positional_encoding")),
            }
            kwargs["stageList"] = self._module_list(cfg.get("custom_stage"))
            kwargs["downSampleFuncs"] = self._module_list(cfg.get("custom_downsample"))
            kwargs["upSampleFuncs"] = self._module_list(cfg.get("custom_upsample"))
            model = repo.HierarchicalCNNLandMarkClassifier(**kwargs)
            route = f"cnn_{spec.input_format.lower()}"
        elif model_type == "attention":
            cfg = model_cfg["attention"]
            activation = (
                load_custom(cfg.get("custom_activation")) or common_cfg["activation"]
            )
            att_common = {
                "numCls": labels.num_classes,
                "dimModel": cfg["dim_model"],
                "lmDim": common_cfg["lm_dim"],
                "LMNum": common_cfg["lm_num"],
                "numLayers": cfg["num_layers"],
                "numHeads": cfg["num_heads"],
                "ffDim": cfg["ff_dim"],
                "useAllLayers": cfg["use_all_layers"],
                "shareLMHead": cfg["share_landmark_head"],
                "kernel": common_cfg["kernel"],
                "actFunc": activation,
                "actDim": common_cfg["activation_dim"],
                "readout": cfg["readout"],
                "evidenceReduce": cfg["evidence_reduce"],
                "scaleBalanced": cfg["scale_balanced"],
                "pool": common_cfg["pool"],
                "dropout": common_cfg["dropout"],
                "useW": common_cfg["use_w"],
                "wPerFeature": common_cfg["w_per_feature"],
                "topK": common_cfg["top_k"],
                "posEncType": cfg["positional_encoding"],
                "posMaxLen": cfg["pos_max_len"],
                "normFirst": cfg["norm_first"],
                "scoreImpl": common_cfg.get("score_impl", "broadcast"),
                "layerList": self._module_list(cfg.get("custom_layer")),
                "downSampleFuncs": self._module_list(cfg.get("custom_downsample")),
                "customPosEnc": load_custom(cfg.get("custom_positional_encoding")),
            }
            if cfg["frontend"] == "external_scalar":
                if spec.input_format != "BF":
                    raise ModelTrainingError(_t("train_build_external_scalar_only_accepts_bf"))
                ext = cfg["external_scalar"]
                vmin, vmax = _scalar_range(self.bundle, self.config)
        # External scalar encoders fit their numeric range from Train only.
                if ext.get("value_min") is None:
                    ext["value_min"] = vmin
                if ext.get("value_max") is None:
                    ext["value_max"] = vmax
                encoder = SharedScalarFloatEncoder(
                    ext["output_dim"],
                    ext["encoder_type"],
                    ext["hidden_dim"],
                    ext["num_basis"],
                    vmin,
                    vmax,
                )
                attention = repo.HierarchicalAttentionLandMarkClassifier(
                    **att_common, dimIn=ext["output_dim"], inputFormat="BLD"
                )
                model = ExternalLiftAttentionWrapper(encoder, attention)
                metadata["external_scalar_range"] = [vmin, vmax]
                route = "attention_external_scalar_bf"
            else:
                kwargs = dict(
                    att_common,
                    dimIn=spec.dim_in,
                    inputFormat=spec.input_format,
                    liftType=cfg["lift_type"],
                    liftDim=cfg["lift_dim"],
                    customLift=load_custom(cfg.get("custom_lift")),
                )
                if spec.input_format == "BCHW":
                    kwargs.update(
                        patchSize=cfg["patch_size"],
                        patchStride=cfg["patch_stride"],
                        patchPadding=cfg["patch_padding"],
                        patchDilation=cfg["patch_dilation"],
                    )
                model = repo.HierarchicalAttentionLandMarkClassifier(**kwargs)
                route = f"attention_native_{spec.input_format.lower()}"
        else:
            direct = model_cfg["direct_landmark"]
            activation = (
                load_custom(direct.get("custom_activation")) or common_cfg["activation"]
            )
            custom_kernel = load_custom(direct.get("custom_kernel"))
            cls = (
                repo.LandMarkLayer3D
                if model_type == "landmark3d"
                else repo.LandMarkLayer4D
            )
            expected = "BLD" if model_type == "landmark3d" else "BCHW"
            if spec.input_format != expected:
                raise ModelTrainingError(_t("train_build_only_accept", p0=f'{model_type}', p1=f'{expected}'))
            model = cls(
                dimMid=spec.dim_in,
                LMNum=common_cfg["lm_num"],
                dimOut=labels.num_classes,
                kernel=common_cfg["kernel"],
                actFunc=activation,
                actDim=common_cfg["activation_dim"],
                pool=common_cfg["pool"],
                topK=common_cfg["top_k"],
                useW=common_cfg["use_w"],
                wPerFeature=common_cfg["w_per_feature"],
                wInit=direct["w_init"],
                kernelPara=direct["kernel_parameters"],
                customKernel=custom_kernel,
                dropout=common_cfg["dropout"],
                eps=direct["eps"],
            )
            route = (
                "landmark_3d_bld" if model_type == "landmark3d" else "landmark_4d_bchw"
            )
        metadata["route_id"] = route
        metadata["parameter_count"] = sum(p.numel() for p in model.parameters())
        metadata["trainable_parameter_count"] = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        return ModelBundle(model, metadata, repo)

    @staticmethod
    def _module_list(specification: Any) -> list[Any] | None:
        if not specification:
            return None
        values = specification if isinstance(specification, list) else [specification]
        return [
            load_custom(item, expected="module") if item else None for item in values
        ]


def build_criterion(
    config: Mapping[str, Any], bundle: DatasetBundle, device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    task_type = config["task"]["type"]
    cfg = config["loss"]
    loss_type = str(cfg["type"]).lower()
    metadata: dict[str, Any] = {"loss_type": loss_type}
    if loss_type == "custom":
        criterion = load_custom(cfg.get("custom"), expected="module")
        return criterion.to(device), metadata
    if task_type == "single_label":
        weight = None
        if loss_type == "weighted_ce":
            weight_cfg = cfg["class_weight"]
            mode = weight_cfg.get("mode", "auto")
            if mode == "manual":
                weight = torch.tensor(
                    weight_cfg["values"], dtype=torch.float32, device=device
                )
            elif (
                weight_cfg.get("resolved_values") is not None
                and bundle.train is None
            ):
                weight = torch.tensor(
                    weight_cfg["resolved_values"], dtype=torch.float32, device=device
                )
            else:
                if bundle.train is None:
                    raise ModelTrainingError(_t("prediction_loss_weights_missing"))
                counts = torch.bincount(
                    bundle.train.y.long(), minlength=bundle.label_spec.num_classes
                ).float()
                if bool(torch.any(counts <= 0)):
                    raise ModelTrainingError(_t("train_build_criterion_weighted_ce_requires_train_have_at_least"))
                weight = counts.sum() / (bundle.label_spec.num_classes * counts)
                weight = weight.to(device)
                weight_cfg["resolved_values"] = weight.detach().cpu().tolist()
                weight_cfg["train_source"] = str(bundle.train.source_path.resolve())
            metadata["class_weight"] = weight.cpu().tolist()
        return nn.CrossEntropyLoss(weight=weight), metadata
    if loss_type == "bce":
        return nn.BCEWithLogitsLoss(), metadata
    if loss_type == "weighted_bce":
        weight_cfg = cfg["pos_weight"]
        mode = weight_cfg.get("mode", "auto")
        if mode == "manual":
            pos_weight = torch.tensor(
                weight_cfg["values"], dtype=torch.float32, device=device
            )
        elif (
            weight_cfg.get("resolved_values") is not None
            and bundle.train is None
        ):
            pos_weight = torch.tensor(
                weight_cfg["resolved_values"], dtype=torch.float32, device=device
            )
        else:
            if bundle.train is None:
                raise ModelTrainingError(_t("prediction_loss_weights_missing"))
            positive = bundle.train.y.sum(0)
            if bool(torch.any(positive <= 0)):
                missing = torch.nonzero(positive <= 0).flatten().tolist()
                raise ModelTrainingError(
                    _t("train_build_criterion_weighted_bce_cannot_calculated_no_positive_samples", p0=f'{missing}')
                )
            pos_weight = ((len(bundle.train) - positive) / positive).to(device)
            weight_cfg["resolved_values"] = pos_weight.detach().cpu().tolist()
            weight_cfg["train_source"] = str(bundle.train.source_path.resolve())
        metadata["pos_weight"] = pos_weight.cpu().tolist()
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight), metadata
    if loss_type == "asl":
        return AsymmetricLossMultiLabel(**cfg["asl"]), {**metadata, **cfg["asl"]}
    raise ModelTrainingError(_t("train_build_criterion_unsupported_loss", p0=f'{loss_type}'))


def landmark_diversity(model: nn.Module, config: Mapping[str, Any]) -> torch.Tensor:
    cfg = config["loss"]["landmark_diversity"]
    if not cfg.get("enabled") or float(cfg.get("weight", 0)) == 0:
        return next(model.parameters()).new_zeros(())
    target: Any = model
    if isinstance(model, ExternalLiftAttentionWrapper):
        target = model.attention_model
    heads = getattr(target, "LMHead", target)
    if isinstance(heads, nn.ModuleList):
        values = [
            head.landmarkDiversityLoss(cfg["margin"], cfg["absolute"]) for head in heads
        ]
        return torch.stack(values).mean()
    if hasattr(heads, "landmarkDiversityLoss"):
        return heads.landmarkDiversityLoss(cfg["margin"], cfg["absolute"])
    raise ModelTrainingError(_t("train_landmark_diversity_current_model_cannot_find_landmark_diversity_interface"))


# ==========================
# Device, precision, parameter groups, optimizer, and scheduler
#
# Resolve one execution device, apply controlled FP16/TF32/FP32 fallback, and
# build optimizer groups and learning-rate schedules from validated settings.
# ==========================
def _xpu_is_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def resolve_device(requested: str) -> torch.device:
    from common.execution_device import select_device
    try:
        return select_device(requested)
    except (ValueError, RuntimeError) as exc:
        raise ModelTrainingError(str(exc)) from exc



def configure_precision(
    config: Mapping[str, Any], device: torch.device
) -> PrecisionState:
    requested = str(config["runtime"].get("precision", "amp_fp16"))
    if requested == "amp_bf16":
        if device.type == "cuda":
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError(_project_message('project_check_015'))
            return PrecisionState(requested, "amp_bf16", True, False)
        return PrecisionState(requested, "fp32", False, False, "BF16 AMP requires a supported GPU; using FP32 on this device")
    if requested == "amp_fp16" and device.type == "cuda":
        return PrecisionState(requested, "amp_fp16", True, False)
    if requested == "amp_fp16":
        return PrecisionState(requested, "fp32", False, False, _t("train_configure_precision_fp16_amp_enabled_cuda_only"))
    if requested == "tf32" and _tf32_available(device):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with contextlib.suppress(Exception):
            torch.set_float32_matmul_precision("high")
        return PrecisionState(requested, "tf32", False, True)
    if requested == "tf32":
        return PrecisionState(requested, "fp32", False, False, _t("train_configure_precision_current_device_does_not_support_tf32"))
    return PrecisionState(requested, "fp32", False, False)


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _cpu_clone(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    return copy.deepcopy(value)


def _tf32_available(device: torch.device) -> bool:
    if device.type != "cuda" or not hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        return False
    if (
        getattr(torch.version, "cuda", None) is None
        or getattr(torch.version, "hip", None) is not None
    ):
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(device)
        return major >= 8
    except Exception:
        return False


def _named_parameter_groups(
    model: nn.Module, config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    custom = list(config["optimizer"].get("parameter_groups") or [])
    named = dict(model.named_parameters())
    assigned: set[str] = set()
    groups: list[dict[str, Any]] = []
    for group_cfg in custom:
        prefixes = list(group_cfg.get("prefixes") or [])
        if not prefixes:
            raise ModelTrainingError(_t("train_named_parameter_groups_optimizer_custom_parameter_set_must_provide_non"))
        names = [
            name
            for name in named
            if any(name == p or name.startswith(p + ".") for p in prefixes)
        ]
        if not names:
            raise ModelTrainingError(
                _t("train_named_parameter_groups_optimizer_parameter_group_prefixes_does_not_match", p0=f'{prefixes}')
            )
        duplicate = assigned.intersection(names)
        if duplicate:
            raise ModelTrainingError(_t("train_named_parameter_groups_optimizer_parameter_set_repeat", p0=f'{sorted(duplicate)[:10]}'))
        assigned.update(names)
        params = [named[name] for name in names if named[name].requires_grad]
        if params:
            groups.append(
                {
                    "params": params,
                    **{
                        k: v
                        for k, v in group_cfg.items()
                        if k in {"lr", "weight_decay"}
                    },
                }
            )
    remaining = [
        (name, param)
        for name, param in named.items()
        if param.requires_grad and name not in assigned
    ]
    if config["optimizer"].get("exclude_bias_norm_from_weight_decay"):
        no_decay, decay = [], []
        for name, parameter in remaining:
            leaf = name.rsplit(".", 1)[-1].lower()
            is_norm = any(
                token in name.lower() for token in ("norm", "bn", "layernorm")
            )
            (
                no_decay if leaf == "bias" or parameter.ndim <= 1 or is_norm else decay
            ).append(parameter)
        if decay:
            groups.append({"params": decay})
        if no_decay:
            groups.append({"params": no_decay, "weight_decay": 0.0})
    elif remaining:
        groups.append({"params": [parameter for _name, parameter in remaining]})
    if not groups:
        raise ModelTrainingError(_t("train_named_parameter_groups_no_trainable_parameters"))
    return groups


def build_optimizer(
    model: nn.Module, config: Mapping[str, Any]
) -> torch.optim.Optimizer:
    cfg = config["optimizer"]
    groups = _named_parameter_groups(model, config)
    common = {"lr": float(cfg["lr"]), "weight_decay": float(cfg["weight_decay"])}
    key = str(cfg["type"]).lower()
    if key == "adamw":
        return torch.optim.AdamW(
            groups,
            **common,
            betas=tuple(cfg["betas"]),
            eps=float(cfg["eps"]),
            amsgrad=bool(cfg["amsgrad"]),
        )
    if key == "adam":
        return torch.optim.Adam(
            groups,
            **common,
            betas=tuple(cfg["betas"]),
            eps=float(cfg["eps"]),
            amsgrad=bool(cfg["amsgrad"]),
        )
    if key == "sgd":
        return torch.optim.SGD(groups, **common, momentum=float(cfg["momentum"]))
    if key == "rmsprop":
        return torch.optim.RMSprop(
            groups, **common, momentum=float(cfg["momentum"]), eps=float(cfg["eps"])
        )
    if key == "adagrad":
        return torch.optim.Adagrad(groups, **common, eps=float(cfg["eps"]))
    if key == "custom":
        specification = cfg.get("custom") or {}
        cls = load_custom(specification, instantiate_class=False)
        if not inspect.isclass(cls):
            raise ModelTrainingError(_t("train_build_optimizer_custom_optimizer_symbol_must_optimizer_class"))
        return cls(groups, **common, **dict(specification.get("kwargs") or {}))
    raise ModelTrainingError(_t("train_build_optimizer_unsupported_optimizer", p0=f"{cfg['type']}"))


def build_scheduler(optimizer: torch.optim.Optimizer, config: Mapping[str, Any]):
    cfg = config["scheduler"]
    key = str(cfg["type"]).lower()
    if key == "none":
        return None
    if key == "steplr":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, int(cfg["step_size"]), float(cfg["gamma"])
        )
    if key == "multisteplr":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, [int(x) for x in cfg["milestones"]], float(cfg["gamma"])
        )
    if key == "cosineannealinglr":
        t_max = int(cfg["t_max"] or config["training"]["epochs"])
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, t_max, eta_min=float(cfg["eta_min"])
        )
    if key == "reducelronplateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=float(cfg["factor"]), patience=int(cfg["patience"])
        )
    if key == "exponentiallr":
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=float(cfg["gamma"])
        )
    if key == "custom":
        specification = cfg.get("custom") or {}
        cls = load_custom(specification, instantiate_class=False)
        return cls(optimizer, **dict(specification.get("kwargs") or {}))
    raise ModelTrainingError(_t("train_build_scheduler_unsupported_scheduler", p0=f"{cfg['type']}"))


# ==========================
# Best-model selection and training-result presentation
#
# Compare Validation metrics according to the configured ordered rules and
# render compact epoch/final summaries without changing selection semantics.
# ==========================
def _metric_value(result: EvaluationResult, name: str) -> float:
    if name.startswith("validation."):
        name = name[len("validation.") :]
    if name in {"loss", "validation.loss"}:
        return float(result.loss)
    value = result.metrics.get(name)
    if value is None or isinstance(value, (dict, list)):
        raise ModelTrainingError(_t("train_metric_value_checkpoint_selection_metric_unavailable", p0=f'{name}'))
    return float(value)


def is_better(
    current: EvaluationResult,
    best: EvaluationResult | None,
    rules: Sequence[Mapping[str, Any]],
) -> bool:
    if not rules:
        raise ModelTrainingError(_t("train_is_better_checkpoint_selection_rules_cannot_empty"))
    for rule in rules:
        value = _metric_value(current, str(rule["metric"]))
        if not math.isfinite(value):
            raise ModelTrainingError(_t("train_is_better_model_selection_metric_nan_inf", p0=f"{rule['metric']}"))
    if best is None:
        return True
    for rule in rules:
        cur = _metric_value(current, str(rule["metric"]))
        old = _metric_value(best, str(rule["metric"]))
        tolerance = float(rule.get("tolerance", 0.0))
        delta = cur - old
        if abs(delta) <= tolerance:
            continue
        return delta < 0 if str(rule.get("mode", "max")) == "min" else delta > 0
    return False


_TRAINING_METRIC_LABELS = {
    "accuracy": "training_metric_accuracy",
    "balanced_accuracy": "training_metric_balanced_accuracy",
    "mcc": "training_metric_mcc",
    "macro_precision": "training_metric_macro_precision",
    "macro_recall": "training_metric_macro_recall",
    "macro_f1": "training_metric_macro_f1",
    "weighted_precision": "training_metric_weighted_precision",
    "weighted_recall": "training_metric_weighted_recall",
    "weighted_f1": "training_metric_weighted_f1",
    "macro_auc": "training_metric_macro_auc",
    "micro_auc": "training_metric_micro_auc",
    "macro_ap": "training_metric_macro_ap",
    "micro_ap": "training_metric_micro_ap",
    "micro_precision": "training_metric_micro_precision",
    "micro_recall": "training_metric_micro_recall",
    "micro_f1": "training_metric_micro_f1",
    "label_wise_accuracy": "training_metric_label_wise_accuracy",
    "subset_accuracy": "training_metric_subset_accuracy",
    "hamming_loss": "training_metric_hamming_loss",
    "fmax": "training_metric_fmax",
    "regularization_loss": "evaluation_regularization_loss",
    "confusion_matrix": "evaluation_confusion_matrix",
    "per_class": "evaluation_per_class",
    "fmax_details": "evaluation_fmax_details",
    "score_scale": "evaluation_score_scale",
    "threshold": "evaluation_threshold",
    "valid_auc_class_count": "evaluation_valid_auc_class_count",
    "valid_ap_class_count": "evaluation_valid_ap_class_count",
}


def _training_metric_label(metric: str, split_name: str | None = None) -> str:
    key = _TRAINING_METRIC_LABELS.get(metric)
    return _t(key, split_name=split_name or _t('validation_split_label')) if key else metric


def _pad_display(text: str, width: int) -> str:
    display_width = sum(2 if ord(character) > 127 else 1 for character in text)
    return text + " " * max(0, width - display_width)


def _format_training_number(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(number):
        return "N/A"
    return f"{number:.16f}"


def print_training_result(
    *,
    epoch: int,
    epochs: int,
    row: Mapping[str, Any],
    selected_metrics: Sequence[str],
    best_epoch: int | None,
    best_result: EvaluationResult | None,
    rules: Sequence[Mapping[str, Any]],
) -> None:
    learning_rate = float(row["lr"])
    print(
        _t('runtime_training_runtime_1777', epoch=epoch, epochs=epochs, learning_rate=learning_rate, p3=terminal_time('%a %b %d %H:%M:%S %Y'))
    )
    columns: list[tuple[str, Any]] = [
        (_t('training_loss_label'), row["train_loss"]),
        (_t('validation_loss_label'), row["validation_loss"]),
    ]
    for metric in selected_metrics:
        key = f"validation_{metric}"
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            columns.append((_training_metric_label(metric), value))

    width = 29
    row_count = max(1, math.ceil(len(columns) / 6))
    base_size, extra = divmod(len(columns), row_count)
    offset = 0
    for row_index in range(row_count):
        group_size = base_size + (1 if row_index < extra else 0)
        group = columns[offset : offset + group_size]
        offset += group_size
        print(" | ".join(_pad_display(label, width) for label, _value in group))
        print(
            " | ".join(
                _pad_display(_format_training_number(value), width)
                for _label, value in group
            )
        )

    if best_epoch is not None and best_result is not None and rules:
        primary = str(rules[0]["metric"])
        primary_name = primary.removeprefix("validation.")
        primary_label = (
            _t('validation_loss_label')
            if primary_name == "loss"
            else _training_metric_label(primary_name)
        )
        print(
            _t("train_print_training_result_current_best_epoch", p0=f'{best_epoch}', p1=f'{primary_label}', p2=f'{_format_training_number(_metric_value(best_result, primary))}')
        )
    else:
        print()


def print_evaluation_result(
    *,
    split: str,
    loss: float,
    metrics: Mapping[str, Any],
    selected_metrics: Sequence[str],
    best_epoch: int | None = None,
    include_details: bool = False,
) -> None:
    """Render the same result layout for training summaries and prediction."""
    split_name = _t('validation_split_label') if split in {"validation", "val"} else _t('test_split_label')
    title = _t('evaluation_result_title', split_name=split_name)
    border = "*" * 10
    print(f"\n{border} {title} {border}")
    if best_epoch is not None:
        print(_t('runtime_training_runtime_1830', best_epoch=best_epoch))
    print(_t('runtime_training_runtime_1831', split_name=split_name, p1=_format_training_number(loss)))
    names = list(dict.fromkeys([*selected_metrics, *metrics])) if include_details else selected_metrics
    for metric in names:
        value = metrics.get(metric)
        label = _training_metric_label(metric, split_name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            formatted = str(value) if metric.startswith('valid_') and isinstance(value, int) else _format_training_number(value)
            print(f"{label}: {formatted}")
        elif include_details and metric in metrics:
            print(f"{label}:")
            print(json.dumps(json_safe(value), ensure_ascii=False, indent=2))
    print("*" * (len(title) + 22) + "\n", flush=True)


def print_final_evaluation_result(
    result: EvaluationResult,
    selected_metrics: Sequence[str],
    best_epoch: int,
) -> None:
    print_evaluation_result(split=result.split, loss=result.loss, metrics=result.metrics,
                            selected_metrics=selected_metrics, best_epoch=best_epoch)


# ==========================
# Complete training lifecycle
#
# Run preflight, epoch training, Validation, checkpointing, early stopping,
# best-checkpoint restoration, final Validation, and optional Test reporting.
# ==========================
class ModelTrainingEngine:
    """Execute preflight, training, execution, selection, and final evaluation.

    Parameters
    ----------
    config : mutable mapping
        Frozen task configuration plus runtime state updated during fallback.
    bundle : DatasetBundle
        Canonical Train, Validation, optional Test, and fitted metadata.
    runtime : TaskRuntime or None
        Persistent task owner. ``None`` is allowed for isolated preflight.

    Lifecycle
    ---------
    ``preflight`` verifies construction, forward/backward execution, and one
    parameter update. ``run`` trains by epoch, evaluates Validation once per
    epoch, selects checkpoints using Validation only, restores the best model,
    and evaluates Test strictly for reporting.
    """

    def __init__(
        self,
        config: MutableMapping[str, Any],
        bundle: DatasetBundle,
        runtime: Any,
    ):
        self.config, self.bundle, self.runtime = config, bundle, runtime
        self.device = resolve_device(config["runtime"]["device"])
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        elif self.device.type == "xpu":
            torch.xpu.set_device(self.device)
        self.precision = configure_precision(config, self.device)
        self.factory = ModelFactory(config, bundle)

    # Preflight and formal training share model/loss construction and precision.
    def preflight(self) -> dict[str, Any]:
        started = time.monotonic()
        print(_t("train_preflight_model_preflight_building_model_testing_forward_pass"), flush=True)
        rng = capture_rng_state()
        try:
            built = self.factory.build()
            model = built.model.to(self.device, dtype=torch.float32)
            criterion, loss_meta = build_criterion(
                self.config, self.bundle, self.device
            )
            optimizer = build_optimizer(model, self.config)
            loader = self.bundle_loader_one()
            batch = next(iter(loader))
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model_forward(
                model, batch, self.device, self.precision.autocast
            )
            y = batch["y"].to(
                self.device,
                dtype=torch.long
                if self.config["task"]["type"] == "single_label"
                else torch.float32,
            )
            loss = criterion(logits.float(), y)
            loss = loss + float(
                self.config["loss"]["landmark_diversity"].get("weight", 0.0)
            ) * landmark_diversity(model, self.config)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(_t("train_preflight_preflight_loss_nan_inf"))
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not bool(
                    torch.isfinite(parameter.grad).all()
                ):
                    raise FloatingPointError(_t("train_preflight_preflight_gradient_exception", p0=f'{name}'))
            clip = self.config["training"].get("gradient_clip_norm")
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            optimizer.step()
            state = copy.deepcopy(model.state_dict())
            model.load_state_dict(state, strict=True)
            result = {
                **built.metadata,
                **loss_meta,
                "preflight_loss": float(loss.detach().cpu()),
                "device": str(self.device),
                "precision": dataclasses.asdict(self.precision),
            }
            print(
                _t("train_preflight_model_preflight_passed_took_s", p0=f'{time.monotonic() - started:.1f}'),
                flush=True,
            )
            return result
        finally:
            restore_rng_state(rng)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            elif self.device.type == "xpu" and hasattr(torch.xpu, "empty_cache"):
                torch.xpu.empty_cache()

    def bundle_loader_one(self):
        return DataLoader(
            self.bundle.train,
            batch_size=min(2, len(self.bundle.train)),
            shuffle=False,
            collate_fn=collate_canonical,
        )

    def run(
        self,
        train_loader: Any,
        val_loader: Any,
        test_loader: Any | None,
    ) -> dict[str, Any]:
        set_seed(int(self.config["training"]["seed"]))
        built = self.factory.build()
        raw_model = built.model.to(self.device, dtype=torch.float32)
        criterion, loss_meta = build_criterion(self.config, self.bundle, self.device)
        from common.configuration import save_model_parameters
        save_model_parameters(self.runtime.config_path, self.config, built.metadata,
                              engine='sequence')
        optimizer = build_optimizer(raw_model, self.config)
        scheduler = build_scheduler(optimizer, self.config)
        scaler = make_scaler(self.precision.active == "amp_fp16")
        train_model: nn.Module = raw_model
        compile_cfg = self.config["runtime"]["compile"]
        compile_mode = compile_cfg.get("mode", "auto")
        compile_error = None
        if compile_mode != "off":
            if not hasattr(torch, "compile"):
                compile_error = _t("train_run_pytorch_installation_does_not_provide_torch_compile")
            else:
                try:
                    train_model = torch.compile(
                        raw_model,
                        backend=compile_cfg["backend"],
                        mode=compile_cfg["compile_mode"],
                        fullgraph=bool(compile_cfg["fullgraph"]),
                        dynamic=bool(compile_cfg["dynamic"]),
                    )
                except Exception as exc:
                    compile_error = f"{type(exc).__name__}: {exc}"
            if compile_error and compile_mode == "required":
                raise ModelTrainingError(compile_error)
            if compile_error:
                print(_t('runtime_training_runtime_1987', compile_error=(format_exception(RuntimeError(compile_error)) if get_language() == 'cn' else compile_error)), flush=True)
                train_model = raw_model
        evaluator = EvaluationEngine(
            self.config, self.bundle.label_spec.label_names, self.config["task"]["type"]
        )
        visualizer = None
        if bool(self.config.get('visualization', {}).get('enabled', False)):
            from common.visualization.sequence import VisualizationRuntime
            try:
                visualizer = VisualizationRuntime(self.config, self.bundle, self.runtime, self.device, self.precision.autocast)
                visualizer.begin(raw_model)
            except Exception as exc:
                print(_t('runtime_training_runtime_1999', p0=(_t('terminal_error_label') if get_language() == 'cn' else type(exc).__name__), exc=(format_exception(exc) if get_language() == 'cn' else exc)), flush=True)
        start_epoch, best_result, best_epoch, no_improve = 1, None, None, 0
        rules = self.config["training"]["checkpoint_selection"]["rules"]
        epochs = int(self.config["training"]["epochs"])
        for epoch in range(start_epoch, epochs + 1):
            if hasattr(getattr(train_loader, "sampler", None), "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            self.runtime.update_status(state="training", phase="training", epoch=epoch)
            started = time.time()
            retry_state = {
                "model": _cpu_clone(raw_model.state_dict()),
                "optimizer": _cpu_clone(optimizer.state_dict()),
                "scaler": _cpu_clone(scaler.state_dict()),
                "rng": capture_rng_state(),
            }
            while True:
                try:
                    train_loss = self._train_epoch(
                        train_model,
                        raw_model,
                        train_loader,
                        criterion,
                        optimizer,
                        scaler,
                    )
                    break
                except (FloatingPointError, RuntimeError) as exc:
                    if self.precision.amp_enabled and self._precision_related(exc):
                        scaler = self._restore_retry_state(
                            raw_model, optimizer, scaler, retry_state
                        )
                        if _tf32_available(self.device):
                            torch.backends.cuda.matmul.allow_tf32 = True
                            torch.backends.cudnn.allow_tf32 = True
                            active, tf32 = "tf32", True
                        else:
                            active, tf32 = "fp32", False
                        self.precision = PrecisionState(
                            self.precision.requested,
                            active,
                            False,
                            tf32,
                            f"epoch {epoch}: {exc}",
                        )
                        scaler = make_scaler(False)
                        print(
                            _t('runtime_training_runtime_2046', p0=active.upper(), epoch=epoch, exc=(format_exception(exc) if get_language() == 'cn' else exc)),
                            flush=True,
                        )
                        continue
                    is_compiled = train_model is not raw_model
                    if is_compiled and compile_mode == "auto":
                        scaler = self._restore_retry_state(
                            raw_model, optimizer, scaler, retry_state
                        )
                        compile_error = f"lazy compile failure at epoch {epoch}: {type(exc).__name__}: {exc}"
                        train_model = raw_model
                        print(
                            _t('runtime_training_runtime_2058', epoch=epoch, exc=(format_exception(exc) if get_language() == 'cn' else exc)),
                            flush=True,
                        )
                        continue
                    raise
            val_result = evaluator.evaluate(
                raw_model,
                val_loader,
                criterion,
                self.device,
                split="validation",
                amp=self.precision.autocast,
                progress=False,
            )
            improved = is_better(val_result, best_result, rules)
            if improved:
                best_result, best_epoch, no_improve = val_result, epoch, 0
                self.runtime.save_checkpoint(
                    "bestStatDict.pt",
                    self._checkpoint(
                        raw_model,
                        epoch,
                        built.metadata,
                    ),
                    epoch,
                )
            else:
                no_improve += 1
            self._step_scheduler(scheduler, val_result)
            last_payload = self._checkpoint(
                raw_model,
                epoch,
                built.metadata,
            )
            self._maybe_process_checkpoint(last_payload, epoch)
            if visualizer is not None:
                try:
                    visualizer.amp = self.precision.autocast
                    visualizer.capture_epoch(raw_model, epoch)
                except Exception as exc:
                    print(_t('runtime_training_runtime_1999', p0=(_t('terminal_error_label') if get_language() == 'cn' else type(exc).__name__), exc=(format_exception(exc) if get_language() == 'cn' else exc)), flush=True)
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": val_result.loss,
                **{
                    f"validation_{k}": v
                    for k, v in val_result.metrics.items()
                    if isinstance(v, (int, float))
                },
                "lr": optimizer.param_groups[0]["lr"],
                "best": improved,
                "seconds": time.time() - started,
            }
            print_training_result(
                epoch=epoch,
                epochs=epochs,
                row=row,
                selected_metrics=self.config["evaluation"]["metrics"],
                best_epoch=best_epoch,
                best_result=best_result,
                rules=rules,
            )
            self.runtime.update_status(
                best_epoch=best_epoch,
                best_metrics=None
                if best_result is None
                else {"loss": best_result.loss, **best_result.metrics},
            )
            self.runtime.sync_epoch_files()
            early = self.config["training"]["early_stopping"]
            if early.get("enabled") and no_improve >= int(early.get("patience", 0)):
                print(
                    _t('runtime_training_runtime_2143', epoch=epoch, no_improve=no_improve), flush=True
                )
                break
        self._maybe_process_checkpoint(last_payload, epoch, final=True)
        best_path = self.runtime.output_dir / "bestStatDict.pt"
        if not best_path.is_file() and self.runtime.cache:
            self.runtime.cache.flush(False)
        print(
            _t("train_run_final_evaluation_restoring_best_model_epoch_re", p0=f'{best_epoch}'),
            flush=True,
        )
        checkpoint = self.runtime.load_checkpoint(best_path)
        raw_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.runtime.update_status(phase="final_validation")
        final_val = evaluator.evaluate(
            raw_model,
            val_loader,
            criterion,
            self.device,
            split="validation",
            amp=self.precision.autocast,
            progress=False,
        )
        threshold = float(self.config["evaluation"]["threshold"].get("value", 0.5))
        threshold_record = None
        if (
            self.config["task"]["type"] == "multi_label"
            and self.config["evaluation"]["threshold"].get("mode")
            == "validation_global"
        ):
            threshold_record = evaluator.calibrate_validation_threshold(
                final_val.predictions
            )
            threshold = float(threshold_record["value"])
            final_val = evaluator.evaluate(
                raw_model,
                val_loader,
                criterion,
                self.device,
                split="validation",
                amp=self.precision.autocast,
                threshold=threshold,
                progress=False,
            )
        final_test = None
        if test_loader is not None:
            print(_t("train_run_final_evaluation_evaluating_test_using_best_model"), flush=True)
            self.runtime.update_status(phase="testing")
            final_test = evaluator.evaluate(
                raw_model,
                test_loader,
                criterion,
                self.device,
                split="test",
                amp=self.precision.autocast,
                threshold=threshold,
                progress=False,
            )
        else:
            print(_t("train_run_final_evaluation_test_data_not_configured_skipping"), flush=True)
        summary = {
            "model": built.metadata,
            "loss": loss_meta,
            "precision": dataclasses.asdict(self.precision),
            "compile_error": compile_error,
            "best_epoch": best_epoch,
            "validation": {"loss": final_val.loss, **final_val.metrics},
            "test": None
            if final_test is None
            else {"loss": final_test.loss, **final_test.metrics},
            "threshold": threshold_record or {"mode": "fixed", "value": threshold},
            "test_used_for_selection": False,
        }
        if visualizer is not None:
            try:
                self.runtime.update_status(phase='visualization')
                # Same validation-only decision threshold used by final metrics.
                visualizer.threshold = float(threshold)
                visualizer.amp = self.precision.autocast
                visualizer.finalize(raw_model, best_epoch)
            except Exception as exc:
                print(_t('runtime_training_runtime_1999', p0=(_t('terminal_error_label') if get_language() == 'cn' else type(exc).__name__), exc=(format_exception(exc) if get_language() == 'cn' else exc)), flush=True)
        from common.prediction_results import score_predictions, normalize_results, write_prediction_results
        from common.output_paths import default_stage_output
        evaluation_dir = default_stage_output(self.runtime.output_dir, 'evaluation_export')
        exported = []
        for split, final_result in (('validation', final_val), ('test', final_test)):
            if final_result is None:
                continue
            prediction = final_result.predictions
            labels = list(prediction.label_names)
            positive = labels.index('malignant') if 'malignant' in labels else None
            scores = score_predictions(prediction.target.numpy(), prediction.probability.numpy(), labels,
                multilabel=self.config['task']['type'] == 'multi_label', threshold=threshold,
                positive_class=positive)
            values = normalize_results(scores, split=split, label_order=labels,
                loss=final_result.loss, loss_definition=self.config['loss']['type'])
            exported.append(write_prediction_results(evaluation_dir, values))
        save_model_parameters(self.runtime.config_path, self.config, built.metadata,
                              engine='sequence', evaluation_metadata={
                                  'threshold': summary['threshold'],
                              })
        print_final_evaluation_result(final_val, evaluator.selected, best_epoch)
        if final_test is not None:
            print_final_evaluation_result(final_test, evaluator.selected, best_epoch)
        print(
            _t("train_run_final_metric_saved", p0=", ".join(map(str, exported))),
            flush=True,
        )
        return summary

    # One epoch owns gradient accumulation, clipping, and precision fallback.
    def _train_epoch(
        self,
        train_model: nn.Module,
        raw_model: nn.Module,
        loader: Any,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: Any,
    ) -> float:
        train_model.train()
        optimizer.zero_grad(set_to_none=True)
        accum = max(1, int(self.config["training"]["gradient_accumulation_steps"]))
        total_batches = len(loader)
        total_loss, total_n = 0.0, 0
        for index, batch in enumerate(loader):
            start = (index // accum) * accum
            window = min(accum, total_batches - start)
            logits = model_forward(
                train_model, batch, self.device, self.precision.autocast
            )
            y = batch["y"].to(
                self.device,
                dtype=torch.long
                if self.config["task"]["type"] == "single_label"
                else torch.float32,
            )
            batch_n = int(y.shape[0])
            loader_batch = getattr(loader, "batch_size", None)
            dataset_size = len(loader.dataset) if hasattr(loader, "dataset") else None
            if loader_batch and dataset_size is not None:
                window_samples = sum(
                    min(
                        int(loader_batch),
                        max(0, int(dataset_size) - batch_index * int(loader_batch)),
                    )
                    for batch_index in range(start, start + window)
                )
            else:
                window_samples = batch_n * window
            task_loss = criterion(logits.float(), y)
            diversity = landmark_diversity(raw_model, self.config)
            loss = (
                task_loss
                + float(self.config["loss"]["landmark_diversity"].get("weight", 0.0))
                * diversity
            )
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(_t("train_train_epoch_training_loss_contains_nan_inf"))
            if getattr(criterion, "reduction", "mean") == "sum":
                task_backward = task_loss / float(max(window_samples, 1))
            else:
                task_backward = task_loss * (batch_n / float(max(window_samples, 1)))
            diversity_backward = (
                float(self.config["loss"]["landmark_diversity"].get("weight", 0.0))
                * diversity
                / float(window)
            )
            scaler.scale(task_backward + diversity_backward).backward()
            task_loss_value = float(task_loss.detach().cpu())
            total_loss += (
                task_loss_value
                if getattr(criterion, "reduction", "mean") == "sum"
                else task_loss_value * batch_n
            )
            total_n += batch_n
            if (index + 1) % accum == 0 or index + 1 == total_batches:
                scaler.unscale_(optimizer)
                clip = self.config["training"].get("gradient_clip_norm")
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(raw_model.parameters(), float(clip))
                for parameter in raw_model.parameters():
                    if parameter.grad is not None and not bool(
                        torch.isfinite(parameter.grad).all()
                    ):
                        raise FloatingPointError(_t("train_train_epoch_training_gradient_contains_nan_inf"))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        return total_loss / max(total_n, 1)

    @staticmethod
    # Epoch-retry state restoration and checkpoint payload construction.
    def _restore_retry_state(
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: Any,
        state: Mapping[str, Any],
    ) -> Any:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        # Loading a scaler state does not reset its per-optimizer unscale stage.
        restored_scaler = make_scaler(scaler.is_enabled())
        restored_scaler.load_state_dict(state["scaler"])
        restore_rng_state(state["rng"])
        optimizer.zero_grad(set_to_none=True)
        return restored_scaler

    def _checkpoint(
        self,
        model: nn.Module,
        epoch: int,
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        return {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "model_metadata": dict(metadata),
        }

    def _maybe_process_checkpoint(self, payload: Mapping[str, Any], epoch: int, *, final: bool = False) -> None:
        out = self.config["output"]
        if not out.get("save_process_checkpoints"):
            return
        interval = int(out.get("checkpoint_interval", 0))
        if not hasattr(self, "_process_checkpoint_epochs"):
            self._process_checkpoint_epochs = frozenset(out.get("checkpoint_epochs", []))
        selected = self._process_checkpoint_epochs
        if getattr(self, '_last_process_checkpoint_epoch', None) == epoch:
            return
        if final or (interval > 0 and epoch % interval == 0) or epoch in selected:
            process_state = {key: payload[key] for key in
                             ("epoch", "model_state_dict", "model_metadata")}
            self.runtime.save_checkpoint(f"epoch_{epoch:04d}.pt", process_state, epoch)
            self._last_process_checkpoint_epoch = epoch
            keep = int(out.get("keep_last_process_checkpoints", 0))
            if keep > 0:
                from common.training.checkpoints import ProcessCheckpointRetention
                if not hasattr(self, "_process_checkpoint_retention"):
                    self._process_checkpoint_retention = ProcessCheckpointRetention(
                        self.runtime.checkpoint_dir, "epoch_"
                    )
                self._process_checkpoint_retention.record(
                    self.runtime.checkpoint_dir / f"epoch_{epoch:04d}.pt",
                    epoch, keep, self._discard_process_checkpoint,
                )

    def _discard_process_checkpoint(self, path: Path) -> None:
        cache = self.runtime.cache
        if cache:
            cached = cache.cache_path(path)
            cached.unlink(missing_ok=True)
            cache.pending.pop(cached, None)
        path.unlink(missing_ok=True)

    def _step_scheduler(self, scheduler: Any, result: EvaluationResult) -> None:
        if scheduler is None:
            return
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(
                _metric_value(
                    result,
                    str(self.config["scheduler"].get("monitor", "loss")).replace(
                        "validation.", ""
                    ),
                )
            )
        else:
            scheduler.step()

    @staticmethod
    def _precision_related(exc: BaseException) -> bool:
        text = str(exc).lower()
        return isinstance(exc, FloatingPointError) or any(
            word in text
            for word in ("half", "float16", "nan", "inf", "overflow", "autocast")
        )

# ==========================
# Model, loss, training, and runtime configuration validation
#
# Check route compatibility and runtime constraints without constructing a
# model, allowing both the wizard and CLI to reject invalid combinations early.
# ==========================
def validate_model_configuration(config: Mapping[str, Any], fmt: str | None) -> list[str]:
    errors: list[str] = []
    model_type = config.get("model", {}).get("type")
    if model_type not in {"cnn", "attention", "landmark3d", "landmark4d"}:
        errors.append(_t("train_validate_model_configuration_model_type_invalid"))
    if model_type == "landmark3d" and fmt != "BLD":
        errors.append(_t("train_validate_model_configuration_landmarklayer3d_only_supports_bld_input"))
    if model_type == "landmark4d" and fmt != "BCHW":
        errors.append(_t("train_validate_model_configuration_landmarklayer4d_only_accepts_bchw"))
    if (
        config.get("model", {}).get("attention", {}).get("frontend")
        == "external_scalar"
        and fmt != "BF"
    ):
        errors.append(_t("train_validate_model_configuration_attention_external_scalar_only_accepts_bf"))
    common = config.get("model", {}).get("common", {})
    score_impl = common.get("score_impl", "broadcast")
    if score_impl not in {"broadcast", "matmul"}:
        errors.append("model.common.score_impl must be broadcast or matmul")
    kernel = common.get("kernel")
    if kernel not in {
        None,
        "rbf",
        "rbf_like",
        "rbf-like",
        "l2",
        "euclidean",
        "cos",
        "cosine",
        "dot",
        "scaled_dot",
        "dot_product",
        "scaled-dot",
        "poly",
        "polynomial",
        "custom",
    }:
        errors.append(_t("train_model_kernel_not_supported", p0=f'{kernel!r}'))
    if model_type in {"cnn", "attention"} and kernel == "custom":
        errors.append(
            _t("train_validate_model_configuration_custom_landmark_kernels_only_available_landmarklayer3d")
        )
    if (
        model_type in {"landmark3d", "landmark4d"}
        and kernel == "custom"
        and not config.get("model", {}).get("direct_landmark", {}).get("custom_kernel")
    ):
        errors.append(
            _t("train_validate_model_configuration_direct_landmark_must_provide_model_direct_landmark")
        )
    activation = common.get("activation")
    if activation not in {
        "identity",
        "sigmoid",
        "softmax",
        "topk",
        "topk_softmax",
        "custom",
    }:
        errors.append(_t("train_validate_model_configuration_invalid_model_common_activation", p0=f'{activation!r}'))
    if activation in {"topk", "topk_softmax"}:
        top_k = common.get("top_k")
        if (
            not isinstance(top_k, int)
            or top_k <= 0
            or top_k > int(common.get("lm_num", 0))
        ):
            errors.append(_t("train_validate_model_configuration_topk_topk_softmax_requires_1_model_common"))
    custom_activation = (
        config.get("model", {}).get("cnn", {}).get("custom_activation")
        if model_type == "cnn"
        else config.get("model", {}).get("attention", {}).get("custom_activation")
        if model_type == "attention"
        else config.get("model", {}).get("direct_landmark", {}).get("custom_activation")
    )
    if activation == "custom" and not custom_activation:
        errors.append(_t("train_validate_model_configuration_custom_activation_selected_model_must_provided_when"))
    cnn = config.get("model", {}).get("cnn", {})
    lists = [
        cnn.get("channels", []),
        cnn.get("kernel_sizes", []),
        cnn.get("strides", []),
    ]
    if model_type == "cnn":
        if not lists[0] or len({len(v) for v in lists}) != 1:
            errors.append(_t("train_validate_model_configuration_cnn_channels_kernel_sizes_strides_must_same"))
        if any(int(k) <= 0 or int(k) % 2 == 0 for k in lists[1]):
            errors.append(_t("train_validate_model_configuration_cnn_kernel_sizes_must_positive_odd"))
    att = config.get("model", {}).get("attention", {})
    if (
        model_type == "attention"
        and int(att.get("dim_model", 0)) % max(1, int(att.get("num_heads", 1))) != 0
    ):
        errors.append(_t("train_validate_model_configuration_attention_dim_model_must_divisible_by_num"))
    if model_type == "attention" and att.get("frontend") == "external_scalar":
        ext = att.get("external_scalar", {})
        if ext.get("value_min") is not None and ext.get("value_max") is not None:
            try:
                invalid_range = float(ext["value_min"]) >= float(ext["value_max"])
            except (TypeError, ValueError):
                invalid_range = True
            if invalid_range:
                errors.append(_t("train_validate_model_configuration_external_scalar_value_min_must_less_than"))
    return errors


def validate_loss_training_configuration(config: Mapping[str, Any], task_type: str | None, get_value: Any) -> list[str]:
    errors: list[str] = []
    loss_type = str(config.get("loss", {}).get("type") or "").lower()
    allowed = (
        {"ce", "weighted_ce", "custom"}
        if task_type == "single_label"
        else {"bce", "weighted_bce", "asl", "custom"}
    )
    if loss_type not in allowed:
        errors.append(_t("train_validate_loss_training_configuratio_does_not_support_loss_type", p0=f'{task_type}', p1=f'{loss_type!r}'))
    if loss_type == "custom" and not config.get("loss", {}).get("custom"):
        errors.append(_t("train_validate_loss_training_configuratio_loss_custom_must_provided_when_loss_type"))
    if loss_type == "weighted_ce":
        weight = config.get("loss", {}).get("class_weight", {})
        if weight.get("mode") not in {"auto", "manual"}:
            errors.append(_t("train_validate_loss_training_configuratio_class_weight_mode_weighted_ce_must_auto"))
        if weight.get("mode") == "manual" and not weight.get("values"):
            errors.append(_t("train_validate_loss_training_configuratio_values_must_provided_when_class_weight_mode"))
    if loss_type == "weighted_bce":
        weight = config.get("loss", {}).get("pos_weight", {})
        if weight.get("mode") not in {"auto", "manual"}:
            errors.append(_t("train_validate_loss_training_configuratio_pos_weight_mode_weighted_bce_must_auto"))
        if weight.get("mode") == "manual" and not weight.get("values"):
            errors.append(_t("train_validate_loss_training_configuratio_values_must_provided_when_pos_weight_mode"))
    epochs = config.get("training", {}).get("epochs")
    if not isinstance(epochs, int) or epochs <= 0:
        errors.append(_t("train_validate_loss_training_configuratio_training_epochs_must_explicitly_set_positive_integer"))
    for path in (
        "training.physical_batch_size",
        "training.gradient_accumulation_steps",
        "training.evaluation_batch_size",
    ):
        try:
            if int(get_value(config, path)) <= 0:
                errors.append(_t("config_apply_overrides_must_positive_integer", p0=f'{path}'))
        except Exception:
            errors.append(_t("train_validate_loss_training_configuratio_missing_invalid", p0=f'{path}'))
    return errors


def validate_optimizer_runtime_configuration(config: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    optimizer_type = str(config.get("optimizer", {}).get("type", "")).lower()
    if optimizer_type == "custom" and not config.get("optimizer", {}).get("custom"):
        errors.append(_t("train_validate_optimizer_runtime_configur_optimizer_custom_must_provided_when_optimizer_type"))
    optimizer_cfg = config.get("optimizer", {})
    if optimizer_type in {"adam", "adamw"}:
        betas = optimizer_cfg.get("betas")
        try:
            invalid_betas = (
                not isinstance(betas, list)
                or len(betas) != 2
                or any(float(item) < 0 or float(item) >= 1 for item in betas)
            )
        except (TypeError, ValueError):
            invalid_betas = True
        if invalid_betas:
            errors.append(_t("train_validate_optimizer_runtime_configur_adam_adamw_betas_must_contain_two_values"))
    for index, group in enumerate(optimizer_cfg.get("parameter_groups") or []):
        if not isinstance(group, Mapping) or not group.get("prefixes"):
            errors.append(_t("train_validate_optimizer_runtime_configur_optimizer_parameter_groups_must_provide_non_empty", p0=f'{index}'))
    scheduler_type = str(config.get("scheduler", {}).get("type", "")).lower()
    if scheduler_type == "custom" and not config.get("scheduler", {}).get("custom"):
        errors.append(_t("train_validate_optimizer_runtime_configur_scheduler_custom_must_provided_when_scheduler_type"))
    if int(config.get("runtime", {}).get("num_workers", 0)) == 0 and config.get(
        "runtime", {}
    ).get("persistent_workers"):
        errors.append(_t("train_validate_optimizer_runtime_configur_persistent_workers_cannot_enabled_when_num_workers"))
    device = config.get("runtime", {}).get("device")
    if (
        not isinstance(device, str)
        or "," in device
        or isinstance(device, (list, tuple))
    ):
        errors.append(_t("train_validate_optimizer_runtime_configur_runtime_device_allows_only_single_device"))
    return errors



# ==========================
# Task-runtime errors and safe filesystem operations
#
# Guard destructive directory actions before task logging, caching, and
# persistence begin.
# ==========================
class RuntimeErrorWithContext(RuntimeError):
    """Raised for runtime failures that carry persistent task context."""

    pass


def _is_dangerous_delete(path: Path, project_root: Path) -> bool:
    resolved = path.resolve()
    anchors = {
        Path(resolved.anchor).resolve(),
        Path.home().resolve(),
        project_root.resolve(),
        project_root.parent.resolve(),
    }
    return resolved in anchors or len(resolved.parts) < 3


def safe_clear_directory(
    path: str | os.PathLike[str],
    project_root: str | os.PathLike[str],
    allowed_root: str | os.PathLike[str] | None = None,
) -> None:
    target = Path(path).resolve()
    root = Path(project_root).resolve()
    if _is_dangerous_delete(target, root):
        raise RuntimeErrorWithContext(_t("train_safe_clear_directory_denied_clearing_hazard_directory", p0=f'{target}'))
    allowed_root = (
        Path(allowed_root).resolve()
        if allowed_root is not None
        else (root / "results").resolve()
    )
    if target == allowed_root:
        raise RuntimeErrorWithContext(_t("train_safe_clear_directory_refuse_empty_output_root_directory_directly", p0=f'{target}'))
    try:
        target.relative_to(allowed_root)
    except ValueError as exc:
        raise RuntimeErrorWithContext(
            _t("train_safe_clear_directory_override_directory_must_within", p0=f'{allowed_root}', p1=f'{target}')
        ) from exc
    if target.exists():
        shutil.rmtree(target)


def _is_config_only_task_directory(
    output_dir: str | os.PathLike[str], config_path: str | os.PathLike[str]
) -> bool:
    output = Path(output_dir).resolve()
    config = Path(config_path).resolve()
    if config != output / "paraDict.pt" or not config.is_file():
        return False
    try:
        return {item.name for item in output.iterdir()} == {"paraDict.pt"}
    except OSError:
        return False


def _remove_temporary_config(path: Path, output_dir: Path) -> None:
    resolved = path.resolve()
    if resolved == output_dir.resolve() / "paraDict.pt":
        return
    with contextlib.suppress(OSError):
        resolved.unlink()


# ==========================
# Linux temporary cache
#
# Stage task-owned writes in /dev/shm before verified synchronization to disk.
# ==========================
class _TeeStream(io.TextIOBase):
    """Mirror one text stream to both the terminal and an open log file.

    Parameters
    ----------
    terminal, log : TextIO
        Destination streams receiving identical writes and flushes.
    lock : threading.Lock
        Shared lock preventing interleaved stdout/stderr log records.
    """

    def __init__(self, terminal: TextIO, log: TextIO, lock: threading.Lock):
        self.terminal, self.log, self.lock = terminal, log, lock

    def write(self, text: str) -> int:
        with self.lock:
            self.terminal.write(text)
            self.terminal.flush()
            self.log.write(text)
            self.log.flush()
        return len(text)

    def flush(self) -> None:
        with self.lock:
            # TextIOBase may flush again after the logger has closed its file.
            if not getattr(self.terminal, "closed", False):
                self.terminal.flush()
            if not self.log.closed:
                self.log.flush()

    @property
    def encoding(self) -> str:
        return getattr(self.terminal, "encoding", "utf-8") or "utf-8"


class TeeLogger:
    """Mirror stdout and stderr to a line-buffered task log.

    Parameters
    ----------
    log_path : Path
        Destination file opened when ``start`` is called.

    Notes
    -----
    ``start`` and ``stop`` are explicit so logging can begin only after the
    task directory exists and original process streams can always be restored.
    """

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.handle: TextIO | None = None
        self.old_out: TextIO | None = None
        self.old_err: TextIO | None = None
        self.lock = threading.Lock()

    def start(self) -> "TeeLogger":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.log_path, "a", encoding="utf-8", buffering=1)
        self.old_out, self.old_err = sys.stdout, sys.stderr
        sys.stdout = _TeeStream(self.old_out, self.handle, self.lock)
        sys.stderr = _TeeStream(self.old_err, self.handle, self.lock)
        return self

    def stop(self) -> None:
        if self.old_out is not None:
            sys.stdout = self.old_out
        if self.old_err is not None:
            sys.stderr = self.old_err
        if self.handle is not None:
            self.handle.flush()
            with contextlib.suppress(OSError):
                os.fsync(self.handle.fileno())
            self.handle.close()
        self.handle = None



class LinuxCache:
    """Manage an optional task-owned cache under Linux ``/dev/shm``.

    Parameters
    ----------
    config : mapping
        Runtime cache settings and disk synchronization policy.
    output_dir : Path
        Final persistent task directory on disk.
    task_id : str
        Stable identifier used to isolate this task's cache directory.

    Notes
    -----
    Cached files are written atomically, copied to their final destinations,
    verified, and removed only after synchronization succeeds. No unrelated
    shared-memory path is ever cleared.
    """

    def __init__(self, config: Mapping[str, Any], output_dir: Path, task_id: str):
        cfg = config["runtime"]["linux_cache"]
        self.enabled = (
            bool(cfg.get("enabled", False))
            and os.name == "posix"
            and os.path.isdir("/dev/shm")
            and os.access("/dev/shm", os.W_OK)
        )
        self.output_dir = output_dir.resolve()
        self.flush_every = max(0, int(cfg.get("flush_every_model_saves", 1)))
        self.min_free_ratio = float(cfg.get("min_free_ratio", 0.15))
        self.min_free_gb = float(cfg.get("min_free_gb", 1.0))
        self.directory: Path | None = None
        self.pending: dict[Path, Path] = {}
        self.save_count = 0
        if self.enabled:
            safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_id)
            self.directory = Path(
                tempfile.mkdtemp(
                    prefix=f"trainer_{safe_id}_{os.getpid()}_", dir="/dev/shm"
                )
            ).resolve()
            atexit.register(self.flush, True)

    def cache_path(self, final_path: Path) -> Path:
        if not self.enabled or self.directory is None:
            return final_path
        try:
            rel = final_path.resolve().relative_to(self.output_dir)
            name = "__".join(rel.parts)
        except ValueError:
            name = final_path.name
        return self.directory / name

    def save_torch(self, final_path: Path, payload: Any) -> Path:
        actual = self.cache_path(final_path)
        atomic_torch_save(actual, payload)
        if actual != final_path:
            self.pending[actual] = final_path.resolve()
            self.save_count += 1
            if self.flush_every > 0 and self.save_count % self.flush_every == 0:
                self.flush(False)
            else:
                self._flush_if_low()
        return actual

    def _flush_if_low(self) -> None:
        if not self.directory:
            return
        usage = shutil.disk_usage(self.directory)
        ratio = usage.free / max(1, usage.total)
        if ratio < self.min_free_ratio or usage.free / (1024**3) < self.min_free_gb:
            self.flush(False)

    def flush(self, final: bool = False) -> int:
        moved = 0
        for cached, target in list(self.pending.items()):
            try:
                if not cached.exists():
                    self.pending.pop(cached, None)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                temp_target = target.with_name(
                    f".{target.name}.cache_flush_{os.getpid()}.tmp"
                )
                shutil.copy2(cached, temp_target)
                if sha256_file(cached) != sha256_file(temp_target):
                    raise IOError(_t('terminal_cache_flush_sha256_mismatch_4a4bf1cb'))
                os.replace(temp_target, target)
                cached.unlink(missing_ok=True)
                self.pending.pop(cached, None)
                moved += 1
            except Exception as exc:
                print(
                    _t('runtime_training_runtime_2900', cached=cached, target=target, exc=(format_exception(exc) if get_language() == 'cn' else exc)),
                    file=sys.__stderr__,
                    flush=True,
                )
        if final and self.directory and not self.pending:
            with contextlib.suppress(OSError):
                self.directory.rmdir()
        return moved


# ==========================
# Persistent task and checkpoint lifecycle
#
# Own task directories, transient locks and status, checkpoints, and cleanup.
# ==========================
class TaskRuntime:
    """Own one task directory and all persistent lifecycle state.

    Parameters
    ----------
    config : mutable mapping
        Complete task configuration containing paths, output, and cache policy.

    Persistent layout
    -----------------
    Persist the task configuration, training log, metrics, and best/optional
    process model weights. Runtime status stays in memory; the transient task
    lock is removed on close.
    """

    def __init__(self, config: MutableMapping[str, Any]):
        self.config = config
        self.project_root = Path(config["paths"]["project_root"]).resolve()
        self.output_dir = Path(config["paths"]["output_dir"]).resolve()
        self.task_id = str(config["task"]["task_id"])
        self.config_path = self.output_dir / "paraDict.pt"
        self.log_path = self.output_dir / "logs" / "train.log"
        self.logger: TeeLogger | None = None
        self.lock_path = self.output_dir / ".task.lock"
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.metrics_dir = default_stage_output(self.output_dir, 'evaluation_export')
        self.cache: LinuxCache | None = None
        self.status: dict[str, Any] = {}
        self._old_signal_handlers: dict[int, Any] = {}

    # New-task creation and existing-task attachment establish ownership.
    def prepare(
        self, frozen_config_path: Path, *, overwrite_confirmed: bool = False,
        save_config: bool = True,
    ) -> None:
        from common.output_paths import EVALUATION_OUTPUTS, MODEL_OUTPUTS, resolve_output_directory
        from common.cli_help import relative_path
        targets = MODEL_OUTPUTS if save_config else EVALUATION_OUTPUTS
        self.output_dir = resolve_output_directory(self.output_dir, targets,
            stage='train' if save_config else 'predict', clear=True)
        self.config['paths']['output_dir'] = relative_path(self.output_dir)
        self.config_path = self.output_dir / 'paraDict.pt'
        self.log_path = self.output_dir / 'logs' / 'train.log'
        self.lock_path = self.output_dir / '.task.lock'
        self.checkpoint_dir = self.output_dir / 'checkpoints'
        self.metrics_dir = default_stage_output(self.output_dir, 'evaluation_export')
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if save_config:
            from common.configuration import save_model_parameters, read_task_config
            save_model_parameters(self.config_path, self.config, engine='sequence')
            if read_task_config(self.config_path) != self.config:
                raise RuntimeErrorWithContext(_t("train_prepare_work_configuration_inconsistent_task_directory_configur"))
        self._write_lock()
        self.cache = LinuxCache(self.config, self.output_dir, self.task_id)
        if save_config:
            log_actual = self.cache.cache_path(self.log_path) if self.cache else self.log_path
            self.logger = TeeLogger(log_actual).start()
        self._install_signal_handlers()
        self.status = self._initial_status()
        print(
            _t('runtime_training_runtime_2995', p0=dt.datetime.now().isoformat(timespec='seconds'), p1=self.output_dir),
            flush=True,
        )


    # Transient locks and signal handlers.
    def _initial_status(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "state": "initialized",
            "phase": "preflight",
            "epoch": 0,
            "best_epoch": None,
            "best_metrics": None,
            "last_disk_checkpoint_epoch": None,
            "cache_pending": False,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "error": None,
        }

    def _write_lock(self) -> None:
        atomic_json(
            self.lock_path,
            {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "task_id": self.task_id,
                "created_at": time.time(),
            },
        )

    def _install_signal_handlers(self) -> None:
        def handler(signum: int, _frame: Any) -> None:
            self.update_status(state="interrupted", error=f"signal {signum}")
            self.close(success=False)
            raise KeyboardInterrupt(f"signal {signum}")

        for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
            if sig is not None:
                with contextlib.suppress(ValueError):
                    self._old_signal_handlers[int(sig)] = signal.getsignal(sig)
                    signal.signal(sig, handler)


    # Training status and checkpoint persistence use atomic final destinations.
    def update_status(self, **changes: Any) -> None:
        self.status.update(changes)
        self.status["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
        if self.cache:
            self.status["cache_pending"] = bool(self.cache.pending)

    def save_checkpoint(
        self, name: str, payload: MutableMapping[str, Any], epoch: int
    ) -> Path:
        payload.setdefault("checkpoint_version", 1)
        payload.setdefault("task_id", self.task_id)
        target = (self.output_dir if name == 'bestStatDict.pt'
                  else self.checkpoint_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.cache:
            actual = self.cache.save_torch(target, payload)
        else:
            atomic_torch_save(target, payload)
            actual = target
        if actual == target or (target.exists() and not actual.exists()):
            self.status["last_disk_checkpoint_epoch"] = epoch
        self.update_status(epoch=epoch)
        return actual

    def load_checkpoint(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        source = Path(path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        try:
            payload = torch.load(source, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(source, map_location="cpu")
        if not isinstance(payload, dict):
            raise RuntimeErrorWithContext(_t("train_load_checkpoint_checkpoint_not_mapping", p0=f'{source}'))
        if payload.get("task_id") not in {None, self.task_id}:
            raise RuntimeErrorWithContext(_t("train_load_checkpoint_checkpoint_task_id_mismatch"))
        return payload


    def sync_epoch_files(self) -> None:
        if self.logger and self.logger.handle:
            self.logger.handle.flush()
        if self.cache:
            cached_log = self.cache.cache_path(self.log_path)
            if cached_log != self.log_path and cached_log.exists():
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached_log, self.log_path)


    # Failure recording and cleanup.
    def fail(self, exc: BaseException) -> None:
        try:
            if get_language() == 'cn':
                print(_t('terminal_training_failure', error=format_exception(exc)), file=sys.stderr)
            else:
                traceback.print_exception(type(exc), exc, exc.__traceback__)
        except (KeyError, ValueError):
            # A broken message must not replace the original training error.
            traceback.print_exception(type(exc), exc, exc.__traceback__)
        self.update_status(
            state="failed", error=f"{type(exc).__name__}: {exc}"
        )

    def close(self, *, success: bool) -> None:
        if self.logger:
            cached_log = self.logger.log_path
            self.logger.stop()
            self.logger = None
            if cached_log != self.log_path and cached_log.exists():
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached_log, self.log_path)
                cached_log.unlink(missing_ok=True)
        if self.cache:
            self.cache.flush(True)
        cache_failed = bool(self.cache and self.cache.pending)
        if success and not cache_failed:
            self.update_status(state="complete", phase="complete", error=None)
        elif cache_failed:
            self.update_status(
                state="failed", error=_t("train_close_linux_cache_still_has_files_could_not")
            )
        with contextlib.suppress(OSError):
            self.lock_path.unlink()
        for sig, previous in self._old_signal_handlers.items():
            with contextlib.suppress(ValueError):
                signal.signal(sig, previous)
        self._old_signal_handlers.clear()


# ==========================
# Evaluation model loading
#
# Rebuild the configured model and restore checkpoint weights only when the
# recorded structure is compatible.
# ==========================
def _load_model_for_action(config: MutableMapping[str, Any], checkpoint_path: Path,
                           *, test_only: bool = False, visualization_splits: Sequence[str] | None = None):
    print(_t("train_load_model_for_action_model_loading_reading_checkpoint", p0=f'{checkpoint_path}'), flush=True)
    started = time.monotonic()
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    metadata = (
        checkpoint.get("model_metadata", {}) if isinstance(checkpoint, Mapping) else {}
    )
    scalar_range = (
        metadata.get("external_scalar_range") if isinstance(metadata, Mapping) else None
    )
    if (
        scalar_range
        and config.get("model", {}).get("attention", {}).get("frontend")
        == "external_scalar"
    ):
        external = config["model"]["attention"]["external_scalar"]
        external["value_min"], external["value_max"] = map(float, scalar_range)
    pipeline = DataPipeline(config)
    print(_t("train_load_model_for_action_model_loading_checkpoint_loaded_preparing_data"), flush=True)
    if visualization_splits is not None:
        bundle = pipeline.prepare_action(metadata.get('input_spec', {}), visualization_splits)
    else:
        bundle = (pipeline.prepare_test(metadata.get("input_spec", {}))
                  if test_only else pipeline.prepare())
    print(_t("train_load_model_for_action_model_loading_data_preparation_completed_building_model"), flush=True)
    built = ModelFactory(config, bundle).build()
    state = (
        checkpoint.get("model_state_dict", checkpoint)
        if isinstance(checkpoint, Mapping)
        else checkpoint
    )
    built.model.load_state_dict(state, strict=True)
    print(
        _t("train_load_model_for_action_model_loading_complete_total_s", p0=f'{time.monotonic() - started:.1f}'),
        flush=True,
    )
    return pipeline, bundle, built
