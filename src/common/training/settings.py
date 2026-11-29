#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Training settings and guided configuration.

Responsibilities
----------------
- Define defaults, parameter metadata and cross-field validation.
- Load, edit and save the active experiment configuration.
"""

from __future__ import annotations


import ast
import builtins
import contextlib
import copy
import dataclasses
import datetime as _dt
import datetime as dt
import json
import math
import os
import re
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Sequence

from common.cli_help import format_exception, relative_path, normalize_paths, display_path, menu_text, print_menu, print_heading

PROJECT_ROOT = Path(__file__).resolve().parents[3]

from common.data_evaluation import (
    DataPipeline,
    _format_cli_command,
    _print_cli_command,
    atomic_write_bytes,
    get_language,
    t as _t,
    validate_evaluation_configuration,
    validate_cross_split,
)
from common.training.runtime import (
    _is_config_only_task_directory,
    _remove_temporary_config,
    audit_custom_file,
    load_custom,
    model_training_field_specs,
    validate_loss_training_configuration,
    validate_model_configuration,
    validate_optimizer_runtime_configuration,
    resolve_model_path,
)

# ==========================
# Configuration schema and field registry
#
# Define defaults, editable field metadata, value kinds, allowed ranges, and
# task-wide validation rules shared by the wizard, config files, and CLI.
# ==========================
VISUAL_STYLE_DEFAULTS = {
    "figure": {
        "figsize": None,
        "facecolor": None
    },
    "header": {
        "fontsize": None,
        "fontweight": None,
        "color": None,
        "align": None
    },
    "caption": {
        "fontsize": None,
        "fontweight": None,
        "color": None,
        "text": None
    },
    "subplot": {
        "fontsize": None,
        "fontweight": None,
        "color": None
    },
    "axes": {
        "label_fontsize": None,
        "label_fontweight": None,
        "label_color": None,
        "tick_fontsize": None,
        "tick_color": None
    },
    "colorbar": {
        "label_fontsize": None,
        "label_fontweight": None,
        "label_color": None,
        "tick_fontsize": None,
        "tick_color": None
    },
    "colormap": {
        "input": None,
        "evidence": None,
        "overlay": None,
        "delta": None
    },
    "layout": {
        "panel_width": None,
        "panel_height": None,
        "panel_gap": None,
        "colorbar_width": None,
        "colorbar_gap": None,
        "outer_margin": None,
        "left": None,
        "right": None,
        "bottom": None,
        "top": None,
        "wspace": None
    },
    "labels": {
        "input_title": None,
        "evidence_title": None,
        "overlay_title": None,
        "delta_title": None,
        "input_colorbar": None,
        "evidence_colorbar": None,
        "overlay_colorbar": None,
        "delta_colorbar": None,
        "x_label": None,
        "y_label": None,
        "input_x_label": None,
        "input_y_label": None,
        "evidence_x_label": None,
        "evidence_y_label": None,
        "overlay_x_label": None,
        "overlay_y_label": None,
        "delta_x_label": None,
        "delta_y_label": None
    }
}


class ConfigError(ValueError):
    """Raised when a configuration cannot be safely interpreted."""


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    """Describe one user-editable configuration field.

    Attributes
    ----------
    path : str
        Dot-separated path used by config files, ``--set``, and the editor.
    kind : str
        Logical input type used for parsing and immediate validation.
    description : str
        Translation key for the field's user-facing explanation.
    choices : tuple
        Optional finite set of accepted values.
    minimum, maximum : float or None
        Optional inclusive numeric bounds.
    example : str
        Optional input example displayed by parameter help.
    editable : bool
        Whether external key-value overrides may change this field.
    """

    path: str
    kind: str
    description: str
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    example: str = ""
    editable: bool = True


def _today() -> str:
    return _dt.datetime.now().strftime("%Y%m%d")


def default_config(project_root: str | os.PathLike[str] = ".") -> dict[str, Any]:
    root = Path(project_root).resolve()
    date = _today()
    return {
        "task": {
            "name": "task",
            "task_id": f"task_{date}",
            "date": date,
            "type": None,
        },
        "paths": {
            "project_root": relative_path(root),
            "model_file": relative_path(root / "src" / "common" / "models" / "sequence.py"),
            "output_dir": relative_path(root / "runs" / f"task_{date}" / "model"),
            "source_config": None,
        },
        "data": {
            "train_path": None,
            "validation_path": None,
            "test_path": None,
            "input_format": None,
            "field_map": {"x": "x", "y": "y", "mask": "mask", "sample_id": "sample_id"},
            "feature_columns": [],
            "label_columns": [],
            "label_names": [],
            "normalization": "none",
            "nan_policy": "error",
            "format_source": None,
            "inspection": {},
            "preprocessing_state": {},
        },
        "model": {
            "type": None,
            "route_id": None,
            "common": {
                "lm_num": 32,
                "lm_dim": 128,
                "kernel": None,
                "activation": "softmax",
                "activation_dim": "LM",
                "pool": "mean",
                "top_k": None,
                "dropout": 0.0,
                "use_w": True,
                "w_per_feature": True,
            },
            "cnn": {
                "channels": [64, 128, 256],
                "kernel_sizes": [3, 3, 3],
                "strides": [1, 2, 2],
                "norm": "none",
                "lift_type": "monotonic",
                "lift_dim": None,
                "positional_encoding": "none",
                "pos_max_len": None,
                "share_landmark_head": True,
                "readout": "reassign",
                "evidence_reduce": "mean",
                "scale_balanced": True,
                "custom_stage": None,
                "custom_downsample": None,
                "custom_upsample": None,
                "custom_lift": None,
                "custom_positional_encoding": None,
                "custom_activation": None,
            },
            "attention": {
                "frontend": "native",
                "dim_model": 128,
                "num_layers": 2,
                "num_heads": 4,
                "ff_dim": 512,
                "use_all_layers": False,
                "norm_first": True,
                "patch_size": 16,
                "patch_stride": None,
                "patch_padding": 0,
                "patch_dilation": 1,
                "lift_type": "monotonic",
                "lift_dim": None,
                "positional_encoding": "sinusoidal",
                "pos_max_len": None,
                "share_landmark_head": True,
                "readout": "pool",
                "evidence_reduce": "mean",
                "scale_balanced": True,
                "custom_layer": None,
                "custom_downsample": None,
                "custom_lift": None,
                "custom_positional_encoding": None,
                "custom_activation": None,
                "external_scalar": {
                    "encoder_type": "shared_rbf",
                    "output_dim": 64,
                    "hidden_dim": 32,
                    "num_basis": 16,
                    "value_min": None,
                    "value_max": None,
                    "clip_quantile": 0.995,
                },
            },
            "direct_landmark": {
                "kernel_parameters": {},
                "custom_kernel": None,
                "custom_activation": None,
                "w_init": 1.0,
                "eps": 1e-8,
            },
        },
        "loss": {
            "type": None,
            "class_weight": {
                "mode": "none",
                "values": None,
                "resolved_values": None,
                "train_source": None,
            },
            "pos_weight": {
                "mode": "none",
                "values": None,
                "resolved_values": None,
                "train_source": None,
            },
            "asl": {
                "gamma_pos": 1.0,
                "gamma_neg": 4.0,
                "clip": 0.05,
                "eps": 1e-8,
                "reduction": "mean",
                "disable_torch_grad_focal_loss": True,
            },
            "custom": None,
            "landmark_diversity": {
                "enabled": False,
                "weight": 0.0,
                "margin": 0.0,
                "absolute": False,
            },
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 1e-3,
            "weight_decay": 0.0,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "momentum": 0.9,
            "amsgrad": False,
            "parameter_groups": [],
            "exclude_bias_norm_from_weight_decay": False,
            "custom": None,
        },
        "scheduler": {
            "type": "none",
            "step_size": 10,
            "gamma": 0.1,
            "milestones": [],
            "t_max": None,
            "eta_min": 0.0,
            "factor": 0.1,
            "patience": 10,
            "monitor": "validation.loss",
            "custom": None,
        },
        "training": {
            "epochs": 500,
            "seed": 42,
            "physical_batch_size": 32,
            "gradient_accumulation_steps": 1,
            "evaluation_batch_size": 32,
            "gradient_clip_norm": 1.0,
            "early_stopping": {"enabled": True, "patience": 200, "min_delta": 0.0},
            "checkpoint_selection": {
                "rules": [{"metric": "loss", "mode": "min", "tolerance": 0.0}],
            },
        },
        "runtime": {
            "device": "auto",
            "num_workers": 0,
            "pin_memory": True,
            "persistent_workers": False,
            "prefetch_factor": 2,
            "precision": "amp_fp16",
            "compile": {
                "mode": "auto",
                "backend": "inductor",
                "compile_mode": "default",
                "fullgraph": False,
                "dynamic": False,
            },
            "linux_cache": {
                "enabled": False,
                "flush_every_model_saves": 1,
                "min_free_ratio": 0.15,
                "min_free_gb": 1.0,
            },
        },
        "visualization": {
            "enabled": False,
            "auto_layout": True,
            "style": copy.deepcopy(VISUAL_STYLE_DEFAULTS),
            "split": "val",
            "sample_mode": "indices",
            "sample_indices": [0],
            "selection_label": -1,
            "correct_count": 1,
            "incorrect_count": 1,
            "logit_candidate_filter": "correct_class",
            "logit_filter_class": 0,
            "logit_large_count": 1,
            "logit_small_count": 1,
            "target_mode": "best_pred",
            "target_class": 0,
            "target_classes": [],
            "max_signal_channels": 12,
            "max_plot_points": 2000,
            "token_umap_enabled": False,
            "token_umap_color_by": "sample",
            "token_umap_position_mode": "region",
            "token_umap_position_bins": 8,
            "token_umap_position_indices": [],
            "token_umap_projection_reference": "final",
            "token_umap_stage_index": -1,
            "token_umap_max_samples": 12,
            "token_umap_sample_indices": [],
            "token_umap_sample_seed": 42,
            "token_umap_max_tokens": 5000,
            "token_umap_max_landmarks": 512,
            "token_umap_max_checkpoints": 0,
            "token_umap_checkpoint_dir": "",
            "token_umap_video": False,
            "token_umap_gif": False,
            "token_umap_video_fps": 6.0,
            "token_umap_ffmpeg_path": "ffmpeg",
            "token_umap_progress": True,
            "token_umap_figure_width": 9.6,
            "token_umap_figure_height": 6.4,
            "token_umap_dpi": 220,
            "token_umap_background": "#ffffff",
            "token_umap_save_transparent": False,
            "token_umap_format": "png",
            "token_umap_tight_layout": False,
            "token_umap_constrained_layout": False,
            "token_umap_margin_left": 0.08,
            "token_umap_margin_right": 0.10,
            "token_umap_margin_top": 0.12,
            "token_umap_margin_bottom": 0.10,
            "token_umap_title_enabled": True,
            "token_umap_title_template": "Token–Landmark UMAP | {model} | epoch {epoch} / {max_epoch}",
            "token_umap_title_fontsize": 12.0,
            "token_umap_title_fontweight": "normal",
            "token_umap_title_location": "center",
            "token_umap_subtitle_enabled": False,
            "token_umap_subtitle_template": "{stage_label} | {split} | {color_by} | {reference}",
            "token_umap_subtitle_fontsize": 8.5,
            "token_umap_footer_enabled": True,
            "token_umap_footer_template": "{gradient_note} | stage {stage} | UMAP geometry is visual, not weighted cosine/RBF score",
            "token_umap_footer_fontsize": 7.5,
            "token_umap_axes_xlabel": "UMAP 1",
            "token_umap_axes_ylabel": "UMAP 2",
            "token_umap_axes_fontsize": 10.0,
            "token_umap_tick_fontsize": 9.0,
            "token_umap_grid": False,
            "token_umap_equal_aspect": False,
            "token_umap_fixed_limits": True,
            "token_umap_xlim": None,
            "token_umap_ylim": None,
            "token_umap_show_spines": True,
            "token_umap_show_ticks": True,
            "token_umap_tick_rotation": 0.0,
            "token_umap_hide_axes": False,
            "token_umap_axes_padding": 0.06,
            "token_umap_legend_enabled": True,
            "token_umap_legend_location": "center left",
            "token_umap_legend_outside_axes": True,
            "token_umap_legend_ncol": 1,
            "token_umap_legend_frameon": False,
            "token_umap_legend_fontsize": 8.0,
            "token_umap_legend_title_fontsize": 8.0,
            "token_umap_legend_marker_scale": 1.0,
            "token_umap_legend_box_anchor": [1.02, 0.55],
            "token_umap_legend_order": ["sample", "landmark", "gradient"],
            "token_umap_legend_show_sample_identity": True,
            "token_umap_legend_show_landmarks": True,
            "token_umap_legend_show_token_gradient": False,
            "token_umap_legend_show_metric_info": False,
            "token_umap_legend_show_group_description": False,
            "token_umap_sample_colors": [],
            "token_umap_position_palette": [],
            "token_umap_landmark_color": "#111111",
            "token_umap_landmark_edgecolor": "#ffffff",
            "token_umap_landmark_marker": "^",
            "token_umap_landmark_size": 22.0,
            "token_umap_landmark_alpha": 1.0,
            "token_umap_token_alpha": 0.82,
            "token_umap_token_size": 3.0,
            "token_umap_token_edgecolor": "none",
            "token_umap_token_linewidth": 0.0,
            "token_umap_gradient_mode": "lightness",
            "token_umap_gradient_min": 0.16,
            "token_umap_gradient_max": 0.58,
            "token_umap_background_grid_alpha": 0.0,
            "token_umap_highlight_color": "#0072B2",
            "token_umap_label_mode": "raw_id",
            "token_umap_sample_alias_map": {},
            "token_umap_position_description": "",
            "token_umap_landmark_show_ids": False,
            "token_umap_landmark_show_count": True,
            "token_umap_landmark_label_mode": "raw_id",
            "token_umap_metrics_enabled": False,
            "token_umap_metrics_panel_position": "auto",
            "token_umap_metrics_show_auc": True,
            "token_umap_metrics_show_mcc": True,
            "token_umap_metrics_show_f1": True,
            "token_umap_metrics_show_acc": True,
            "token_umap_metrics_show_loss": False,
            "token_umap_metrics_source": "",
            "token_umap_metrics_curve_csv": "",
            "token_umap_metrics_mode": "current_values",
            "token_umap_metrics_highlight_current_epoch": True,
            "token_umap_metrics_curve_linewidth": 1.0,
            "token_umap_metrics_fontsize": 8.0,
            "token_umap_metrics_panel_width_ratio": 0.28,
            "token_umap_metrics_panel_height_ratio": 0.20,
            "token_umap_layout_mode": "single",
            "token_umap_layout_include_legend_panel": True,
            "token_umap_layout_include_metrics_panel": False,
            "token_umap_layout_include_progress_panel": True,
            "token_umap_progress_enabled": True,
            "token_umap_progress_style": "bar",
            "token_umap_progress_position": "top",
            "token_umap_progress_show_epoch_fraction": True,
            "token_umap_progress_show_reference": True,
            "token_umap_progress_bar_height": 0.010,
            "token_umap_progress_bar_color": "#0072B2",
            "token_umap_progress_bar_background": "#e6e6e6",
            "token_umap_trace_enabled": False,
            "token_umap_trace_mode": "none",
            "token_umap_trace_history_frames": 2,
            "token_umap_trace_alpha_decay": 0.55,
            "token_umap_trace_linewidth": 1.0,
            "token_umap_trace_color_mode": "sample",
            "token_umap_trace_per_sample": True,
            "token_umap_trace_selected_token_indices": [],
            "token_umap_trace_selected_landmark_indices": [],
            "token_umap_trace_show_current_marker": True,
            "token_umap_movie_enabled": False,
            "token_umap_movie_fps": 6.0,
            "token_umap_movie_codec": "libx264",
            "token_umap_movie_crf": 18,
            "token_umap_movie_gif_enabled": False,
            "token_umap_movie_gif_scale": 960,
            "token_umap_movie_cleanup_intermediate_frames": False,
            "token_umap_movie_max_frames": 0,
            "token_umap_movie_frame_selection_strategy": "even",
            "token_umap_movie_progress_bar": True,
            "token_umap_point_size": 3.0,
            "token_umap_sample_alpha": 0.82,
            "token_umap_landmark_size": 16.0,
            "token_umap_landmark_alpha": 0.90,
            "token_umap_min_dist": 0.01,
            "token_umap_random_state": 42,
            "replay_interval": 10,
            "include_epoch0": True,
            "keep_replay_checkpoints": True,
            "save_best": True,
            "save_primary_figure": True,
            "save_scale_figures": False,
            "save_normalized_figure": False,
            "save_roi_mask": False,
            "save_raw_evidence": False,
            "save_landmark_heatmaps": False,
            "score_types": ["response", "dist"],
            "topk": 10,
            "full_heatmap_max_tokens": 256,
            "max_landmarks_to_plot": 32,
            "overlay_alpha": 0.5,
            "overlay_alphas": [0.5, 0.3],
            "style_template": "paper_balanced",
            "render_dpi": 220,
            "show_delta_panel": False,
            "roi_normalization": "robust_maxabs",
            "roi_quantile": 0.95,
            "roi_eps": 1.0e-6,
            "roi_direction_reduce": "mean",
            "roi_strength_reduce": "geomean",
            "roi_agreement": "continuous",
            "roi_percentile": 80.0,
            "roi_min_strength": 0.15,
            "video_mode": "none",
            "video_fps": 5.0,
            "gif_loop": 0,
            "video_include_best": True,
            "video_min_frames": 2,
            "video_max_width": 1920,
            "video_max_height": 1080,
            "draw_frame_label": False,
            "ffmpeg_path": "ffmpeg",
        },
        "evaluation": {
            "metrics": [],
            "threshold": {
                "mode": "fixed",
                "value": 0.5,
                "grid_start": 0.0,
                "grid_end": 1.0,
                "grid_step": 0.01,
            },
        },
        "output": {
            "overwrite": False,
            "save_process_checkpoints": False,
            "checkpoint_interval": 0,
            "checkpoint_epochs": [],
            "keep_last_process_checkpoints": 0,
        },
        "draft_state": {
            "completed_steps": [],
            "current_step": "task_type",
            "last_successful_step": None,
            "validation_status": "not_run",
            "validation_error": None,
            "pending_overrides": [],
            "updated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        },
        "provenance": {
            "source_config_path": None,
            "overrides": [],
        },
    }


FIELD_SPECS: dict[str, FieldSpec] = {
    s.path: s
    for s in [
        FieldSpec("task.type", "choice", "config_module_task_type_2", ("single_label", "multi_label")),
        FieldSpec("paths.output_dir", "path", "config_module_final_directory_task"),
        FieldSpec("data.train_path", "path", "config_module_path_training_set_file"),
        FieldSpec("data.validation_path", "path", "config_module_path_validation_set_file"),
        FieldSpec("data.test_path", "path_or_null", "config_module_optional_test_set_file_path"),
        FieldSpec(
            "data.feature_columns",
            "str_list",
            "config_module_feature_column_name_tabular_data",
            example='["lead_1","lead_2"]',
        ),
        FieldSpec(
            "data.label_columns",
            "str_list",
            "config_module_label_column_name_table_data",
            example='["class_a","class_b"]',
        ),
        FieldSpec(
            "data.label_names",
            "str_list",
            "config_module_category_names_order_model_output",
            example='["label_a","label_b","label_c"]',
        ),
        FieldSpec("data.field_map.x", "str", "config_module_feature_field_name"),
        FieldSpec("data.field_map.y", "str", "config_module_label_field_name"),
        FieldSpec("data.field_map.mask", "str", "config_module_optional_mask_field_name"),
        FieldSpec("data.field_map.sample_id", "str", "config_module_sample_identification_field_name"),
        FieldSpec(
            "data.input_format", "choice", "config_module_locks_input_format", ("BF", "BLD", "BCHW")
        ),
        FieldSpec(
            "data.normalization",
            "choice",
            "config_module_numerical_normalization",
            ("none", "zscore", "minmax"),
        ),
        FieldSpec(
            "data.nan_policy", "choice", "config_module_non_finite_feature_processing_strategy", ("error", "zero")
        ),
        FieldSpec(
            "model.type",
            "choice",
            "config_module_model_type_2",
            ("cnn", "attention", "landmark3d", "landmark4d"),
        ),
        FieldSpec("model.common.lm_num", "int", "config_module_number_landmarks", minimum=1),
        FieldSpec(
            "model.common.lm_dim", "int", "config_module_hierarchical_model_landmark_input_dimension", minimum=1
        ),
        FieldSpec(
            "model.common.kernel",
            "choice_or_null",
            "config_module_landmark_kernel_built_options_rbf_l2_cosine",
            ("rbf", "l2", "cosine", "dot", "poly", "custom"),
        ),
        FieldSpec("model.common.activation", "str", "config_module_landmark_response_activation"),
        FieldSpec(
            "model.common.readout",
            "str",
            "config_module_read_only_readout_configuration_field",
            editable=False,
        ),
        FieldSpec(
            "model.cnn.channels",
            "int_list",
            "config_module_number_channels_each_stage_cnn_list_length",
            example="[32,64,128]",
        ),
        FieldSpec(
            "model.cnn.kernel_sizes",
            "int_list",
            "config_module_odd_kernel_size_each_cnn_stage_list",
            example="[15,15,15,15]",
        ),
        FieldSpec(
            "model.cnn.strides",
            "int_list",
            "config_module_positive_integer_stride_each_cnn_stage_list",
            example="[1,1,2,2]",
        ),
        FieldSpec("model.cnn.readout", "choice", "field_cnn_readout", ("pool", "reassign")),
        FieldSpec(
            "model.cnn.custom_activation",
            "mapping_or_null",
            "config_module_custom_cnn_activation_file_symbol_kwargs",
        ),
        FieldSpec(
            "model.cnn.custom_stage", "mapping_list_or_null", "config_module_cnn_custom_stage_component_list"
        ),
        FieldSpec(
            "model.cnn.custom_downsample",
            "mapping_list_or_null",
            "config_module_cnn_custom_downsample_component_list",
        ),
        FieldSpec(
            "model.cnn.custom_upsample",
            "mapping_list_or_null",
            "config_module_cnn_custom_upsample_component_list",
        ),
        FieldSpec("model.cnn.custom_lift", "mapping_or_null", "config_module_cnn_custom_lift_component"),
        FieldSpec(
            "model.cnn.custom_positional_encoding",
            "mapping_or_null",
            "config_module_cnn_custom_positional_encoding_component",
        ),
        FieldSpec("model.attention.dim_model", "int", "config_module_transformer_dimension", minimum=1),
        FieldSpec("model.attention.num_layers", "int", "config_module_number_transformer_layers", minimum=1),
        FieldSpec(
            "model.attention.num_heads", "int", "config_module_number_attention_heads", minimum=1
        ),
        FieldSpec("model.attention.ff_dim", "int", "config_module_feedforward_network_hides_dimension", minimum=1),
        FieldSpec(
            "model.attention.frontend",
            "choice",
            "config_module_attention_input_encoding_route",
            ("native", "external_scalar"),
        ),
        FieldSpec(
            "model.attention.readout",
            "choice",
            "field_attention_readout",
            ("pool", "reassign"),
        ),
        FieldSpec(
            "model.attention.custom_activation",
            "mapping_or_null",
            "config_module_custom_attention_activation_file_symbol_kwargs",
        ),
        FieldSpec(
            "model.attention.custom_layer",
            "mapping_list_or_null",
            "config_module_attention_custom_layer_list",
        ),
        FieldSpec(
            "model.attention.custom_downsample",
            "mapping_list_or_null",
            "config_module_attention_custom_downsample_component_list",
        ),
        FieldSpec(
            "model.attention.custom_lift",
            "mapping_or_null",
            "config_module_attention_custom_lift_component",
        ),
        FieldSpec(
            "model.attention.custom_positional_encoding",
            "mapping_or_null",
            "config_module_attention_custom_positional_encoding_component",
        ),
        FieldSpec(
            "model.direct_landmark.custom_kernel",
            "mapping_or_null",
            "config_module_direct_landmark_custom_kernel",
        ),
        FieldSpec(
            "model.direct_landmark.custom_activation",
            "mapping_or_null",
            "config_module_custom_direct_landmark_activation",
        ),
        FieldSpec(
            "model.direct_landmark.kernel_parameters",
            "mapping",
            "config_module_direct_landmark_kernelpara_dictionary",
        ),
        FieldSpec("loss.custom", "mapping_or_null", "config_module_customize_loss_component"),
        FieldSpec("optimizer.custom", "mapping_or_null", "config_module_customize_optimizer_class"),
        FieldSpec("scheduler.custom", "mapping_or_null", "config_module_customize_scheduler_class"),
        FieldSpec("loss.type", "str", "config_module_loss_type_task_type_determines_allowed_values"),
        FieldSpec(
            "loss.landmark_diversity.weight",
            "float",
            "config_module_landmark_diversity_regularization_weight",
            minimum=0.0,
        ),
        FieldSpec(
            "loss.landmark_diversity.margin",
            "float",
            "config_module_landmark_diversity_regularization_margin",
            minimum=0.0,
        ),
        FieldSpec(
            "optimizer.type",
            "choice",
            "config_module_optimizer_type",
            ("AdamW", "Adam", "SGD", "RMSprop", "Adagrad", "custom"),
        ),
        FieldSpec(
            "optimizer.lr",
            "float",
            "config_module_learning_rate",
            minimum=0.0,
            example="0.0002",
        ),
        FieldSpec("optimizer.weight_decay", "float", "config_module_weight_decay", minimum=0.0),
        FieldSpec(
            "scheduler.type",
            "choice",
            "config_module_scheduler_type",
            (
                "none",
                "StepLR",
                "MultiStepLR",
                "CosineAnnealingLR",
                "ReduceLROnPlateau",
                "ExponentialLR",
                "custom",
            ),
        ),
        FieldSpec("visualization.enabled", "bool", "config_module_visualization_enabled"),
        FieldSpec("visualization.auto_layout", "bool", "config_module_visualization_auto_layout"),
        FieldSpec("visualization.split", "choice", "config_module_visualization_split", ("train", "val", "test", "all")),
        FieldSpec("visualization.sample_mode", "choice", "config_module_visualization_sample_mode", ("indices", "correct", "incorrect", "both", "logit_extremes")),
        FieldSpec("visualization.sample_indices", "int_list_allow_empty", "config_module_visualization_sample_indices"),
        FieldSpec("visualization.selection_label", "int", "config_module_visualization_selection_label", minimum=-1),
        FieldSpec("visualization.correct_count", "int", "config_module_visualization_correct_count", minimum=0),
        FieldSpec("visualization.incorrect_count", "int", "config_module_visualization_incorrect_count", minimum=0),
        FieldSpec("visualization.logit_candidate_filter", "choice", "config_module_visualization_logit_filter", ("all", "correct_class", "correct_per_class")),
        FieldSpec("visualization.logit_filter_class", "int", "config_module_visualization_logit_class", minimum=0),
        FieldSpec("visualization.logit_large_count", "int", "config_module_visualization_logit_large", minimum=0),
        FieldSpec("visualization.logit_small_count", "int", "config_module_visualization_logit_small", minimum=0),
        FieldSpec("visualization.target_mode", "choice", "config_module_visualization_target_mode", ("best_pred", "pred", "true", "fixed", "all", "selected")),
        FieldSpec("visualization.target_class", "int", "config_module_visualization_target_class", minimum=0),
        FieldSpec("visualization.target_classes", "int_list_allow_empty", "config_module_visualization_target_classes"),
        FieldSpec("visualization.max_signal_channels", "int", "config_module_visualization_max_signal_channels", minimum=1),
        FieldSpec("visualization.max_plot_points", "int", "config_module_visualization_max_plot_points", minimum=100),
        FieldSpec("visualization.token_umap_enabled", "bool", "Token-Landmark UMAP visualization switch"),
        FieldSpec("visualization.token_umap_color_by", "choice", "Token coloring mode", ("sample", "position")),
        FieldSpec("visualization.token_umap_position_mode", "choice", "Token position grouping mode", ("exact", "region")),
        FieldSpec("visualization.token_umap_position_bins", "int", "Number of token position regions", minimum=1),
        FieldSpec("visualization.token_umap_position_indices", "int_list_allow_empty", "Exact token position indices"),
        FieldSpec("visualization.token_umap_projection_reference", "choice", "Shared UMAP reference frame", ("final", "first", "pooled")),
        FieldSpec("visualization.token_umap_stage_index", "int", "Token feature stage index, -1 for last", minimum=-1),
        FieldSpec("visualization.token_umap_max_samples", "int", "Maximum samples for token UMAP", minimum=1),
        FieldSpec("visualization.token_umap_sample_indices", "int_list_allow_empty", "Explicit sample indices"),
        FieldSpec("visualization.token_umap_sample_seed", "int", "Sample selection random seed", minimum=0),
        FieldSpec("visualization.token_umap_max_tokens", "int", "Maximum displayed tokens", minimum=2),
        FieldSpec("visualization.token_umap_max_landmarks", "int", "Maximum displayed landmarks", minimum=1),
        FieldSpec("visualization.token_umap_max_checkpoints", "int", "Maximum checkpoint frames; 0 means all", minimum=0),
        FieldSpec("visualization.token_umap_checkpoint_dir", "str", "Optional checkpoint directory"),
        FieldSpec("visualization.token_umap_video", "bool", "Encode token UMAP frames to MP4"),
        FieldSpec("visualization.token_umap_gif", "bool", "Encode token UMAP frames to GIF"),
        FieldSpec("visualization.token_umap_video_fps", "float", "Token UMAP movie frame rate", minimum=1.0, maximum=30.0),
        FieldSpec("visualization.token_umap_ffmpeg_path", "str", "ffmpeg executable"),
        FieldSpec("visualization.token_umap_progress", "bool", "Interactive progress reporter switch"),
        FieldSpec("visualization.token_umap_point_size", "float", "Token marker size", minimum=0.1),
        FieldSpec("visualization.token_umap_sample_alpha", "float", "Token opacity", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_landmark_size", "float", "Landmark marker size", minimum=0.1),
        FieldSpec("visualization.token_umap_landmark_alpha", "float", "Landmark opacity", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_min_dist", "float", "UMAP min_dist", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_random_state", "int", "UMAP random seed", minimum=0),
        FieldSpec("visualization.token_umap_figure_width", "float", "Token UMAP figure width", minimum=1.0),
        FieldSpec("visualization.token_umap_figure_height", "float", "Token UMAP figure height", minimum=1.0),
        FieldSpec("visualization.token_umap_dpi", "int", "Token UMAP DPI", minimum=40, maximum=600),
        FieldSpec("visualization.token_umap_background", "str", "Token UMAP background"),
        FieldSpec("visualization.token_umap_save_transparent", "bool", "Save transparent token UMAP"),
        FieldSpec("visualization.token_umap_format", "choice", "Static token UMAP format", ("png", "pdf", "svg")),
        FieldSpec("visualization.token_umap_tight_layout", "bool", "Use tight layout"),
        FieldSpec("visualization.token_umap_constrained_layout", "bool", "Use constrained layout"),
        FieldSpec("visualization.token_umap_margin_left", "float", "Left figure margin", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_margin_right", "float", "Right figure margin", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_margin_top", "float", "Top figure margin", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_margin_bottom", "float", "Bottom figure margin", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_title_enabled", "bool", "Show token UMAP title"),
        FieldSpec("visualization.token_umap_title_template", "str", "Token UMAP title template"),
        FieldSpec("visualization.token_umap_title_fontsize", "float", "Title font size", minimum=1.0),
        FieldSpec("visualization.token_umap_title_fontweight", "str", "Title font weight"),
        FieldSpec("visualization.token_umap_title_location", "choice", "Title location", ("center", "left", "right")),
        FieldSpec("visualization.token_umap_subtitle_enabled", "bool", "Show subtitle"),
        FieldSpec("visualization.token_umap_subtitle_template", "str", "Subtitle template"),
        FieldSpec("visualization.token_umap_subtitle_fontsize", "float", "Subtitle font size", minimum=1.0),
        FieldSpec("visualization.token_umap_footer_enabled", "bool", "Show footer note"),
        FieldSpec("visualization.token_umap_footer_template", "str", "Footer template"),
        FieldSpec("visualization.token_umap_footer_fontsize", "float", "Footer font size", minimum=1.0),
        FieldSpec("visualization.token_umap_axes_xlabel", "str", "X axis label"),
        FieldSpec("visualization.token_umap_axes_ylabel", "str", "Y axis label"),
        FieldSpec("visualization.token_umap_axes_fontsize", "float", "Axis label size", minimum=1.0),
        FieldSpec("visualization.token_umap_tick_fontsize", "float", "Tick label size", minimum=1.0),
        FieldSpec("visualization.token_umap_grid", "bool", "Show grid"),
        FieldSpec("visualization.token_umap_equal_aspect", "bool", "Use equal aspect"),
        FieldSpec("visualization.token_umap_fixed_limits", "bool", "Use fixed limits"),
        FieldSpec("visualization.token_umap_xlim", "float_list_or_null", "Explicit x limits"),
        FieldSpec("visualization.token_umap_ylim", "float_list_or_null", "Explicit y limits"),
        FieldSpec("visualization.token_umap_show_spines", "bool", "Show axis spines"),
        FieldSpec("visualization.token_umap_show_ticks", "bool", "Show axis ticks"),
        FieldSpec("visualization.token_umap_tick_rotation", "float", "Tick rotation", minimum=-180.0, maximum=180.0),
        FieldSpec("visualization.token_umap_hide_axes", "bool", "Hide axes"),
        FieldSpec("visualization.token_umap_axes_padding", "float", "Automatic axis padding fraction", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_legend_enabled", "bool", "Show token UMAP legend"),
        FieldSpec("visualization.token_umap_legend_location", "str", "Legend location"),
        FieldSpec("visualization.token_umap_legend_outside_axes", "bool", "Place legend outside axes"),
        FieldSpec("visualization.token_umap_legend_ncol", "int", "Legend columns", minimum=1),
        FieldSpec("visualization.token_umap_legend_frameon", "bool", "Legend frame"),
        FieldSpec("visualization.token_umap_legend_fontsize", "float", "Legend font size", minimum=1.0),
        FieldSpec("visualization.token_umap_legend_title_fontsize", "float", "Legend title size", minimum=1.0),
        FieldSpec("visualization.token_umap_legend_marker_scale", "float", "Legend marker scale", minimum=0.1),
        FieldSpec("visualization.token_umap_legend_box_anchor", "float_list_or_null", "Legend anchor"),
        FieldSpec("visualization.token_umap_legend_order", "str_list", "Legend block order"),
        FieldSpec("visualization.token_umap_legend_show_sample_identity", "bool", "Show sample identity"),
        FieldSpec("visualization.token_umap_legend_show_landmarks", "bool", "Show landmark entry"),
        FieldSpec("visualization.token_umap_legend_show_token_gradient", "bool", "Show token gradient note"),
        FieldSpec("visualization.token_umap_legend_show_metric_info", "bool", "Show metrics in legend"),
        FieldSpec("visualization.token_umap_legend_show_group_description", "bool", "Show group description"),
        FieldSpec("visualization.token_umap_sample_colors", "str_list", "Sample colors"),
        FieldSpec("visualization.token_umap_position_palette", "str_list", "Position palette"),
        FieldSpec("visualization.token_umap_landmark_color", "str", "Landmark color"),
        FieldSpec("visualization.token_umap_landmark_edgecolor", "str", "Landmark edge color"),
        FieldSpec("visualization.token_umap_landmark_marker", "str", "Landmark marker"),
        FieldSpec("visualization.token_umap_landmark_size", "float", "Landmark size", minimum=0.1),
        FieldSpec("visualization.token_umap_landmark_alpha", "float", "Landmark opacity", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_token_alpha", "float", "Token opacity", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_token_size", "float", "Token size", minimum=0.1),
        FieldSpec("visualization.token_umap_token_edgecolor", "str", "Token edge color"),
        FieldSpec("visualization.token_umap_token_linewidth", "float", "Token edge width", minimum=0.0),
        FieldSpec("visualization.token_umap_gradient_mode", "choice", "Sample gradient mode", ("lightness", "none")),
        FieldSpec("visualization.token_umap_gradient_min", "float", "Minimum gradient lightness", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_gradient_max", "float", "Maximum gradient lightness", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_background_grid_alpha", "float", "Background grid alpha", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_highlight_color", "str", "Highlight color"),
        FieldSpec("visualization.token_umap_label_mode", "choice", "Sample label mode", ("raw_id", "alias", "hidden")),
        FieldSpec("visualization.token_umap_sample_alias_map", "mapping", "Sample alias map"),
        FieldSpec("visualization.token_umap_position_description", "str", "Position description"),
        FieldSpec("visualization.token_umap_landmark_show_ids", "bool", "Show landmark IDs"),
        FieldSpec("visualization.token_umap_landmark_show_count", "bool", "Show landmark count"),
        FieldSpec("visualization.token_umap_landmark_label_mode", "choice", "Landmark label mode", ("raw_id", "hidden")),
        FieldSpec("visualization.token_umap_metrics_enabled", "bool", "Show metrics panel"),
        FieldSpec("visualization.token_umap_metrics_panel_position", "choice", "Metrics panel position", ("auto", "side", "bottom")),
        FieldSpec("visualization.token_umap_metrics_show_auc", "bool", "Show AUC"),
        FieldSpec("visualization.token_umap_metrics_show_mcc", "bool", "Show MCC"),
        FieldSpec("visualization.token_umap_metrics_show_f1", "bool", "Show F1"),
        FieldSpec("visualization.token_umap_metrics_show_acc", "bool", "Show ACC"),
        FieldSpec("visualization.token_umap_metrics_show_loss", "bool", "Show loss"),
        FieldSpec("visualization.token_umap_metrics_source", "str", "Metrics JSON path"),
        FieldSpec("visualization.token_umap_metrics_curve_csv", "str", "Metrics curve CSV path"),
        FieldSpec("visualization.token_umap_metrics_mode", "choice", "Metrics mode", ("current_values", "curves", "both")),
        FieldSpec("visualization.token_umap_metrics_highlight_current_epoch", "bool", "Highlight current epoch"),
        FieldSpec("visualization.token_umap_metrics_curve_linewidth", "float", "Curve line width", minimum=0.1),
        FieldSpec("visualization.token_umap_metrics_fontsize", "float", "Metrics font size", minimum=1.0),
        FieldSpec("visualization.token_umap_metrics_panel_width_ratio", "float", "Side metrics width ratio", minimum=0.05, maximum=0.8),
        FieldSpec("visualization.token_umap_metrics_panel_height_ratio", "float", "Bottom metrics height ratio", minimum=0.05, maximum=0.8),
        FieldSpec("visualization.token_umap_layout_mode", "choice", "Layout mode", ("single", "umap_plus_side", "umap_plus_bottom")),
        FieldSpec("visualization.token_umap_layout_include_legend_panel", "bool", "Include legend panel"),
        FieldSpec("visualization.token_umap_layout_include_metrics_panel", "bool", "Include metrics panel"),
        FieldSpec("visualization.token_umap_layout_include_progress_panel", "bool", "Include progress panel"),
        FieldSpec("visualization.token_umap_progress_enabled", "bool", "Show frame progress"),
        FieldSpec("visualization.token_umap_progress_style", "choice", "Progress style", ("bar", "text", "both")),
        FieldSpec("visualization.token_umap_progress_position", "str", "Progress position"),
        FieldSpec("visualization.token_umap_progress_show_epoch_fraction", "bool", "Show epoch fraction"),
        FieldSpec("visualization.token_umap_progress_show_reference", "bool", "Show reference type"),
        FieldSpec("visualization.token_umap_progress_bar_height", "float", "Progress bar height", minimum=0.001),
        FieldSpec("visualization.token_umap_progress_bar_color", "str", "Progress bar color"),
        FieldSpec("visualization.token_umap_progress_bar_background", "str", "Progress bar background"),
        FieldSpec("visualization.token_umap_trace_enabled", "bool", "Enable trace"),
        FieldSpec("visualization.token_umap_trace_mode", "choice", "Trace mode", ("none", "token_centroid", "landmark_centroid", "selected_points", "both", "all")),
        FieldSpec("visualization.token_umap_trace_history_frames", "int", "Trace history", minimum=1),
        FieldSpec("visualization.token_umap_trace_alpha_decay", "float", "Trace alpha decay", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.token_umap_trace_linewidth", "float", "Trace line width", minimum=0.1),
        FieldSpec("visualization.token_umap_trace_color_mode", "choice", "Trace color mode", ("sample", "neutral")),
        FieldSpec("visualization.token_umap_trace_per_sample", "bool", "Trace per sample"),
        FieldSpec("visualization.token_umap_trace_selected_token_indices", "int_list_allow_empty", "Selected trace token indices"),
        FieldSpec("visualization.token_umap_trace_selected_landmark_indices", "int_list_allow_empty", "Selected trace landmark indices"),
        FieldSpec("visualization.token_umap_trace_show_current_marker", "bool", "Show current trace marker"),
        FieldSpec("visualization.token_umap_movie_enabled", "bool", "Movie enabled"),
        FieldSpec("visualization.token_umap_movie_fps", "float", "Movie FPS", minimum=1.0, maximum=30.0),
        FieldSpec("visualization.token_umap_movie_codec", "str", "Movie codec"),
        FieldSpec("visualization.token_umap_movie_crf", "int", "Movie CRF", minimum=0, maximum=51),
        FieldSpec("visualization.token_umap_movie_gif_enabled", "bool", "GIF enabled"),
        FieldSpec("visualization.token_umap_movie_gif_scale", "int", "GIF width", minimum=2),
        FieldSpec("visualization.token_umap_movie_cleanup_intermediate_frames", "bool", "Cleanup frame PNGs"),
        FieldSpec("visualization.token_umap_movie_max_frames", "int", "Maximum movie frames; 0 means all", minimum=0),
        FieldSpec("visualization.token_umap_movie_frame_selection_strategy", "choice", "Frame selection", ("all", "even")),
        FieldSpec("visualization.token_umap_movie_progress_bar", "bool", "Movie progress bar"),
        FieldSpec("visualization.replay_interval", "int", "config_module_visualization_replay_interval", minimum=0),
        FieldSpec("visualization.include_epoch0", "bool", "config_module_visualization_include_epoch0"),
        FieldSpec("visualization.keep_replay_checkpoints", "bool", "config_module_visualization_keep_replay"),
        FieldSpec("visualization.save_best", "bool", "config_module_visualization_save_best"),
        FieldSpec("visualization.save_primary_figure", "bool", "config_module_visualization_save_primary_figure"),
        FieldSpec("visualization.save_scale_figures", "bool", "config_module_visualization_save_scale_figures"),
        FieldSpec("visualization.save_normalized_figure", "bool", "config_module_visualization_save_normalized_figure"),
        FieldSpec("visualization.save_roi_mask", "bool", "config_module_visualization_save_roi_mask"),
        FieldSpec("visualization.save_raw_evidence", "bool", "config_module_visualization_save_raw_evidence"),
        FieldSpec("visualization.save_landmark_heatmaps", "bool", "config_module_visualization_save_landmark_heatmaps"),
        FieldSpec("visualization.score_types", "str_list", "config_module_visualization_score_types"),
        FieldSpec("visualization.topk", "int", "config_module_visualization_topk", minimum=1),
        FieldSpec("visualization.full_heatmap_max_tokens", "int", "config_module_visualization_heatmap_tokens", minimum=1),
        FieldSpec("visualization.max_landmarks_to_plot", "int", "config_module_visualization_max_landmarks", minimum=1),
        FieldSpec("visualization.overlay_alpha", "float", "config_module_visualization_overlay_alpha", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.overlay_alphas", "float_list", "config_module_visualization_overlay_alphas"),
        FieldSpec("visualization.style_template", "choice", "config_module_visualization_style_template", ("paper_compact", "paper_balanced", "presentation_wide", "debug_dense")),
        FieldSpec("visualization.compact_header", "bool", "config_module_visualization_compact_header"),
        FieldSpec("visualization.render_dpi", "int", "config_module_visualization_render_dpi", minimum=40, maximum=600),
        FieldSpec("visualization.show_delta_panel", "bool", "config_module_visualization_show_delta"),
        FieldSpec("visualization.roi_normalization", "choice", "config_module_visualization_roi_normalization", ("robust_maxabs", "maxabs", "rms", "none")),
        FieldSpec("visualization.roi_quantile", "float", "config_module_visualization_roi_quantile", minimum=0.000001, maximum=1.0),
        FieldSpec("visualization.roi_eps", "float", "config_module_visualization_roi_eps", minimum=0.0),
        FieldSpec("visualization.roi_direction_reduce", "choice", "config_module_visualization_roi_direction", ("mean", "median")),
        FieldSpec("visualization.roi_strength_reduce", "choice", "config_module_visualization_roi_strength", ("geomean", "mean", "min")),
        FieldSpec("visualization.roi_agreement", "choice", "config_module_visualization_roi_agreement", ("continuous", "none")),
        FieldSpec("visualization.roi_percentile", "float", "config_module_visualization_roi_percentile", minimum=0.0, maximum=100.0),
        FieldSpec("visualization.roi_min_strength", "float", "config_module_visualization_roi_min_strength", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.video_mode", "choice", "config_module_visualization_video_mode", ("none", "mp4", "gif", "both")),
        FieldSpec("visualization.video_fps", "float", "config_module_visualization_video_fps", minimum=0.1),
        FieldSpec("visualization.gif_loop", "int", "config_module_visualization_gif_loop", minimum=0),
        FieldSpec("visualization.video_include_best", "bool", "config_module_visualization_video_include_best"),
        FieldSpec("visualization.video_min_frames", "int", "config_module_visualization_video_min_frames", minimum=2),
        FieldSpec("visualization.video_max_width", "int", "config_module_visualization_video_max_width", minimum=2),
        FieldSpec("visualization.video_max_height", "int", "config_module_visualization_video_max_height", minimum=2),
        FieldSpec("visualization.draw_frame_label", "bool", "config_module_visualization_frame_label"),
        FieldSpec("visualization.ffmpeg_path", "str", "config_module_visualization_ffmpeg_path"),
        FieldSpec("training.epochs", "int", "config_module_maximum_epoch_must_set_explicitly", minimum=1),
        FieldSpec("training.seed", "int", "config_module_global_random_seed", minimum=0),
        FieldSpec(
            "training.early_stopping.patience",
            "int",
            "config_module_early_stop_waiting_epoch_number_0_means",
            minimum=0,
        ),
        FieldSpec(
            "training.physical_batch_size", "int", "config_module_single_device_physical_batch", minimum=1
        ),
        FieldSpec(
            "training.gradient_accumulation_steps", "int", "config_module_cumulative_step_count_gradient", minimum=1
        ),
        FieldSpec(
            "training.evaluation_batch_size",
            "int",
            "config_module_validation_test_batch_size",
            minimum=1,
            editable=False,
        ),
        FieldSpec(
            "training.checkpoint_selection.rules",
            "mapping_list_or_null",
            "config_module_validation_only_best_checkpoint_selection_rules_only",
            example='[{"metric":"macro_auc","mode":"max","tolerance":0}]',
        ),
        FieldSpec("runtime.device", "str", "config_module_auto_cpu_single_device_such_as_cuda"),
        FieldSpec("runtime.num_workers", "int", "config_module_number_dataloader_workers", minimum=0),
        FieldSpec(
            "runtime.linux_cache.flush_every_model_saves",
            "int",
            "config_module_synchronize_linux_cache_disk_every_number_times",
            minimum=1,
        ),
        FieldSpec(
            "runtime.precision", "choice", "config_module_precision_strategy", ("amp_fp16", "amp_bf16", "tf32", "fp32")
        ),
        FieldSpec(
            "runtime.compile.mode",
            "choice",
            "config_module_torch_compile_auto_attempts_compilation_off_disables",
            ("auto", "off"),
        ),
        FieldSpec("evaluation.metrics", "str_list", "config_module_evaluation_metrics_enabled_current_task"),
        FieldSpec(
            "evaluation.threshold.mode",
            "choice",
            "config_module_multi_label_threshold_strategy",
            ("fixed", "validation_global"),
        ),
        FieldSpec(
            "evaluation.threshold.value",
            "float",
            "config_module_fixed_global_threshold",
            minimum=0.0,
            maximum=1.0,
        ),
        FieldSpec(
            "output.save_process_checkpoints", "bool", "config_module_save_additional_intermediate_checkpoints"
        ),
        FieldSpec(
            "output.checkpoint_interval",
            "int",
            "config_module_intermediate_checkpoint_interval_0_disables_interval_ba",
            minimum=0,
        ),
    ]
}

FIELD_SPECS.update({
    s.path: s
    for s in [
        FieldSpec("visualization.style", "mapping_or_null", "config_module_visualization_style"),
        FieldSpec("visualization.style.figure.figsize", "float_list_or_null", "config_module_visualization_style_figure_figsize"),
        FieldSpec("visualization.style.figure.facecolor", "str_or_null", "config_module_visualization_style_figure_facecolor"),
        FieldSpec("visualization.style.header.fontsize", "float_or_null", "config_module_visualization_style_header_fontsize", minimum=0.1),
        FieldSpec("visualization.style.header.fontweight", "choice_or_null", "config_module_visualization_style_header_fontweight", ("ultralight", "light", "normal", "regular", "book", "medium", "roman", "semibold", "demibold", "demi", "bold", "heavy", "extra bold", "black")),
        FieldSpec("visualization.style.header.color", "str_or_null", "config_module_visualization_style_header_color"),
        FieldSpec("visualization.style.header.align", "choice_or_null", "config_module_visualization_style_header_align", ("left", "center", "right")),
        FieldSpec("visualization.style.caption.fontsize", "float_or_null", "config_module_visualization_style_caption_fontsize", minimum=0.1),
        FieldSpec("visualization.style.caption.fontweight", "choice_or_null", "config_module_visualization_style_caption_fontweight", ("ultralight", "light", "normal", "regular", "book", "medium", "roman", "semibold", "demibold", "demi", "bold", "heavy", "extra bold", "black")),
        FieldSpec("visualization.style.caption.color", "str_or_null", "config_module_visualization_style_caption_color"),
        FieldSpec("visualization.style.caption.text", "str_or_null", "config_module_visualization_style_caption_text"),
        FieldSpec("visualization.style.subplot.fontsize", "float_or_null", "config_module_visualization_style_subplot_fontsize", minimum=0.1),
        FieldSpec("visualization.style.subplot.fontweight", "choice_or_null", "config_module_visualization_style_subplot_fontweight", ("ultralight", "light", "normal", "regular", "book", "medium", "roman", "semibold", "demibold", "demi", "bold", "heavy", "extra bold", "black")),
        FieldSpec("visualization.style.subplot.color", "str_or_null", "config_module_visualization_style_subplot_color"),
        FieldSpec("visualization.style.axes.label_fontsize", "float_or_null", "config_module_visualization_style_axes_label_fontsize", minimum=0.1),
        FieldSpec("visualization.style.axes.label_fontweight", "choice_or_null", "config_module_visualization_style_axes_label_fontweight", ("ultralight", "light", "normal", "regular", "book", "medium", "roman", "semibold", "demibold", "demi", "bold", "heavy", "extra bold", "black")),
        FieldSpec("visualization.style.axes.label_color", "str_or_null", "config_module_visualization_style_axes_label_color"),
        FieldSpec("visualization.style.axes.tick_fontsize", "float_or_null", "config_module_visualization_style_axes_tick_fontsize", minimum=0.1),
        FieldSpec("visualization.style.axes.tick_color", "str_or_null", "config_module_visualization_style_axes_tick_color"),
        FieldSpec("visualization.style.colorbar.label_fontsize", "float_or_null", "config_module_visualization_style_colorbar_label_fontsize", minimum=0.1),
        FieldSpec("visualization.style.colorbar.label_fontweight", "choice_or_null", "config_module_visualization_style_colorbar_label_fontweight", ("ultralight", "light", "normal", "regular", "book", "medium", "roman", "semibold", "demibold", "demi", "bold", "heavy", "extra bold", "black")),
        FieldSpec("visualization.style.colorbar.label_color", "str_or_null", "config_module_visualization_style_colorbar_label_color"),
        FieldSpec("visualization.style.colorbar.tick_fontsize", "float_or_null", "config_module_visualization_style_colorbar_tick_fontsize", minimum=0.1),
        FieldSpec("visualization.style.colorbar.tick_color", "str_or_null", "config_module_visualization_style_colorbar_tick_color"),
        FieldSpec("visualization.style.colormap.input", "str_or_null", "config_module_visualization_style_colormap_input"),
        FieldSpec("visualization.style.colormap.evidence", "str_or_null", "config_module_visualization_style_colormap_evidence"),
        FieldSpec("visualization.style.colormap.overlay", "str_or_null", "config_module_visualization_style_colormap_overlay"),
        FieldSpec("visualization.style.colormap.delta", "str_or_null", "config_module_visualization_style_colormap_delta"),
        FieldSpec("visualization.style.layout.panel_width", "float_or_null", "config_module_visualization_style_layout_panel_width", minimum=0.01),
        FieldSpec("visualization.style.layout.panel_height", "float_or_null", "config_module_visualization_style_layout_panel_height", minimum=0.01),
        FieldSpec("visualization.style.layout.panel_gap", "float_or_null", "config_module_visualization_style_layout_panel_gap", minimum=0.0),
        FieldSpec("visualization.style.layout.colorbar_width", "float_or_null", "config_module_visualization_style_layout_colorbar_width", minimum=0.01),
        FieldSpec("visualization.style.layout.colorbar_gap", "float_or_null", "config_module_visualization_style_layout_colorbar_gap", minimum=0.0),
        FieldSpec("visualization.style.layout.outer_margin", "float_or_null", "config_module_visualization_style_layout_outer_margin", minimum=0.0),
        FieldSpec("visualization.style.layout.left", "float_or_null", "config_module_visualization_style_layout_left", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.style.layout.right", "float_or_null", "config_module_visualization_style_layout_right", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.style.layout.bottom", "float_or_null", "config_module_visualization_style_layout_bottom", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.style.layout.top", "float_or_null", "config_module_visualization_style_layout_top", minimum=0.0, maximum=1.0),
        FieldSpec("visualization.style.layout.wspace", "float_or_null", "config_module_visualization_style_layout_wspace", minimum=0.0),
        FieldSpec("visualization.style.labels.input_title", "str_or_null", "config_module_visualization_style_labels_input_title"),
        FieldSpec("visualization.style.labels.evidence_title", "str_or_null", "config_module_visualization_style_labels_evidence_title"),
        FieldSpec("visualization.style.labels.overlay_title", "str_or_null", "config_module_visualization_style_labels_overlay_title"),
        FieldSpec("visualization.style.labels.delta_title", "str_or_null", "config_module_visualization_style_labels_delta_title"),
        FieldSpec("visualization.style.labels.input_colorbar", "str_or_null", "config_module_visualization_style_labels_input_colorbar"),
        FieldSpec("visualization.style.labels.evidence_colorbar", "str_or_null", "config_module_visualization_style_labels_evidence_colorbar"),
        FieldSpec("visualization.style.labels.overlay_colorbar", "str_or_null", "config_module_visualization_style_labels_overlay_colorbar"),
        FieldSpec("visualization.style.labels.delta_colorbar", "str_or_null", "config_module_visualization_style_labels_delta_colorbar"),
        FieldSpec("visualization.style.labels.x_label", "str_or_null", "config_module_visualization_style_labels_x_label"),
        FieldSpec("visualization.style.labels.y_label", "str_or_null", "config_module_visualization_style_labels_y_label"),
        FieldSpec("visualization.style.labels.input_x_label", "str_or_null", "config_module_visualization_style_labels_input_x_label"),
        FieldSpec("visualization.style.labels.input_y_label", "str_or_null", "config_module_visualization_style_labels_input_y_label"),
        FieldSpec("visualization.style.labels.evidence_x_label", "str_or_null", "config_module_visualization_style_labels_evidence_x_label"),
        FieldSpec("visualization.style.labels.evidence_y_label", "str_or_null", "config_module_visualization_style_labels_evidence_y_label"),
        FieldSpec("visualization.style.labels.overlay_x_label", "str_or_null", "config_module_visualization_style_labels_overlay_x_label"),
        FieldSpec("visualization.style.labels.overlay_y_label", "str_or_null", "config_module_visualization_style_labels_overlay_y_label"),
        FieldSpec("visualization.style.labels.delta_x_label", "str_or_null", "config_module_visualization_style_labels_delta_x_label"),
        FieldSpec("visualization.style.labels.delta_y_label", "str_or_null", "config_module_visualization_style_labels_delta_y_label"),
    ]
})


# Model, training, runtime, and output fields supplied by the runtime module.
FIELD_SPECS.update(model_training_field_specs(FieldSpec))


_DERIVED_PATHS = {
    "task.name",
    "task.task_id",
    "task.date",
    "paths.project_root",
    "paths.model_file",
    "paths.source_config",
    "data.inspection",
    "data.preprocessing_state",
    "data.input_spec",
    "data.label_mapping",
    "data.format_source",
    "model.route_id",
    "loss.class_weight.resolved_values",
    "loss.class_weight.train_source",
    "loss.pos_weight.resolved_values",
    "loss.pos_weight.train_source",
    "output.overwrite",
}
_DERIVED_PREFIXES = ("draft_state.", "provenance.")


# ==========================
# Parameter paths, value parsing, and single-field validation
#
# Resolve nested dot/index paths, parse JSON-compatible values, and enforce a
# FieldSpec before a change is admitted into a candidate configuration.
# ==========================
def _inferred_kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list) and all(
        isinstance(v, int) and not isinstance(v, bool) for v in value
    ):
        return "int_list"
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "str_list"
    if isinstance(value, Mapping):
        return "mapping"
    return "json"


def _register_remaining_fields(value: Any, prefix: str = "") -> None:
    if prefix in FIELD_SPECS:
        return
    if isinstance(value, Mapping) and value:
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            _register_remaining_fields(item, path)
        return
    editable = prefix not in _DERIVED_PATHS and not prefix.startswith(_DERIVED_PREFIXES)
    FIELD_SPECS[prefix] = FieldSpec(
        prefix,
        _inferred_kind(value),
        "config_register_remaining_fields_advanced_configuration_items",
        editable=editable,
    )


_register_remaining_fields(default_config("."))


_SEGMENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?:\[(\d+)\])?")


def _parts(path: str) -> list[str | int]:
    result: list[str | int] = []
    if not path or path.startswith(".") or path.endswith("."):
        raise ConfigError(_t("config_parts_invalid_parameter_path", p0=f'{path!r}'))
    for token in path.split("."):
        match = _SEGMENT_RE.fullmatch(token)
        if not match:
            raise ConfigError(_t("config_parts_invalid_parameter_path_segment", p0=f'{token!r}'))
        result.append(match.group(1))
        if match.group(2) is not None:
            result.append(int(match.group(2)))
    return result


def get_value(config: Any, path: str) -> Any:
    value = config
    for part in _parts(path):
        try:
            value = value[part]
        except (KeyError, IndexError, TypeError) as exc:
            raise ConfigError(_t("config_get_value_parameter_does_not_exist_configuration", p0=f'{path}')) from exc
    return value


def set_value(config: Any, path: str, value: Any) -> None:
    if isinstance(value, str) and (path in {"paths.project_root", "paths.model_file", "paths.output_dir"} or path.endswith(("_path", ".file"))):
        value = display_path(value)
    parts = _parts(path)
    parent = config
    for part in parts[:-1]:
        try:
            parent = parent[part]
        except (KeyError, IndexError, TypeError) as exc:
            raise ConfigError(_t("config_get_value_parameter_does_not_exist_configuration", p0=f'{path}')) from exc
    last = parts[-1]
    try:
        parent[last] = value
    except (KeyError, IndexError, TypeError) as exc:
        raise ConfigError(_t("config_set_value_unable_modify_parameter", p0=f'{path}')) from exc


def parse_value(text: str) -> Any:
    value = text.strip()
    if not value:
        return ""
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        lowered = value.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        if lowered in {"null", "none"}:
            return None
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return value


def parse_override(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise ConfigError(_t("config_parse_override_use_parameter_path_new_value_key_value"))
    path, raw = text.split("=", 1)
    path = path.strip()
    if not path:
        raise ConfigError(_t("config_parse_override_parameter_path_cannot_empty"))
    return path, parse_value(raw)


def _check_kind(spec: FieldSpec, value: Any) -> None:
    kind = spec.kind
    ok = True
    if kind == "str_or_null":
        ok = value is None or isinstance(value, str)
    elif kind == "str":
        ok = isinstance(value, str)
    elif kind == "path":
        ok = isinstance(value, str) and bool(value.strip())
    elif kind == "path_or_null":
        ok = value is None or isinstance(value, str)
    elif kind == "bool":
        ok = isinstance(value, bool)
    elif kind == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind == "float":
        ok = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    elif kind == "int_or_null":
        ok = value is None or (isinstance(value, int) and not isinstance(value, bool))
    elif kind == "float_or_null":
        ok = value is None or (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    elif kind in {"int_or_pair", "int_or_pair_or_null"}:
        ok = value is None and kind.endswith("_or_null")
        if value is not None:
            ok = (isinstance(value, int) and not isinstance(value, bool)) or (
                isinstance(value, list)
                and len(value) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
            )
    elif kind in {"choice", "choice_or_null"}:
        ok = (value is None and kind.endswith("_or_null")) or value in spec.choices
    elif kind == "int_list":
        ok = (
            isinstance(value, list)
            and bool(value)
            and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        )
    elif kind == "int_list_allow_empty":
        ok = isinstance(value, list) and all(
            isinstance(v, int) and not isinstance(v, bool) for v in value
        )
    elif kind == "float_list":
        ok = (
            isinstance(value, list)
            and bool(value)
            and all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
                for v in value
            )
        )
    elif kind == "float_list_or_null":
        ok = value is None or (
            isinstance(value, list)
            and bool(value)
            and all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
                for v in value
            )
        )
    elif kind == "str_list":
        ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
    elif kind == "mapping":
        ok = isinstance(value, Mapping)
    elif kind == "mapping_or_null":
        ok = value is None or isinstance(value, Mapping)
    elif kind == "mapping_list_or_null":
        ok = value is None or (
            isinstance(value, list)
            and all(v is None or isinstance(v, Mapping) for v in value)
        )
    elif kind == "mapping_list":
        ok = isinstance(value, list) and all(isinstance(v, Mapping) for v in value)
    if not ok:
        raise ConfigError(_t("config_check_kind_requires_type_received", p0=f'{spec.path}', p1=f'{kind}', p2=f'{value!r}'))
    numeric_values: list[float] = []
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric_values = [float(value)]
    elif kind in {"int_or_pair", "int_or_pair_or_null"} and isinstance(value, list):
        numeric_values = [float(item) for item in value]
    for numeric in numeric_values:
        if spec.minimum is not None and numeric < spec.minimum:
            raise ConfigError(_t("config_check_kind_must", p0=f'{spec.path}', p1=f'{spec.minimum}'))
        if spec.maximum is not None and numeric > spec.maximum:
            raise ConfigError(_t("config_check_kind_must_2", p0=f'{spec.path}', p1=f'{spec.maximum}'))


def visual_style_with_defaults(value: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fill only optional display keys when a saved task predates their schema."""
    result = copy.deepcopy(VISUAL_STYLE_DEFAULTS)
    if isinstance(value, Mapping):
        for group, settings in value.items():
            if isinstance(settings, Mapping) and isinstance(result.get(group), dict):
                result[group].update(copy.deepcopy(settings))
            else:
                result[group] = copy.deepcopy(settings)
    return result


def validate_visual_style(value: Mapping[str, Any] | None) -> None:
    """Validate optional appearance fields without changing model settings."""
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise ConfigError(_t("visual_style_invalid_mapping", path="visualization.style"))
    for group, settings in value.items():
        prefix = "visualization.style." + str(group)
        if group not in VISUAL_STYLE_DEFAULTS:
            raise ConfigError(_t("visual_style_unknown_field", path=prefix))
        if not isinstance(settings, Mapping):
            raise ConfigError(_t("visual_style_invalid_mapping", path=prefix))
        for key, item in settings.items():
            path = prefix + "." + str(key)
            if key not in VISUAL_STYLE_DEFAULTS[group]:
                raise ConfigError(_t("visual_style_unknown_field", path=path))
            _check_kind(FIELD_SPECS[path], item)
            if item is None:
                continue
            if key.endswith("color"):
                from matplotlib.colors import is_color_like
                if not is_color_like(item):
                    raise ConfigError(_t("visual_style_invalid_color", path=path, value=repr(item)))
            if group == "colormap":
                from matplotlib import colormaps
                try:
                    colormaps.get_cmap(item)
                except (ValueError, TypeError) as exc:
                    raise ConfigError(_t("visual_style_invalid_colormap", path=path, value=repr(item))) from exc
            if path == "visualization.style.figure.figsize":
                if len(item) != 2 or any(float(dimension) <= 0 for dimension in item):
                    raise ConfigError(_t("visual_style_invalid_figsize"))
    layout = value.get("layout", {})
    if isinstance(layout, Mapping):
        for low, high in (("left", "right"), ("bottom", "top")):
            if layout.get(low) is not None and layout.get(high) is not None and layout[low] >= layout[high]:
                raise ConfigError(_t("visual_style_invalid_boundaries"))


def default_metrics(task_type: str) -> list[str]:
    if task_type == "single_label":
        return ["accuracy", "macro_f1", "mcc"]
    if task_type == "multi_label":
        return ["macro_auc", "macro_ap", "macro_f1", "micro_f1", "fmax"]
    return []


def _task_name_error(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return _t("config_task_name_error_task_name_cannot_empty")
    if value != value.strip():
        return _t("config_task_name_error_task_name_cannot_begin_end_spaces")
    forbidden = sorted(set(re.findall(r'[<>:"/\\|?*\x00-\x1f]', value)))
    if forbidden:
        return _t("config_task_name_error_task_name_contains_characters_invalid_file_names") + " ".join(
            repr(char) for char in forbidden
        )
    if value.endswith("."):
        return _t("config_task_name_error_task_name_cannot_end_period")
    if value in {".", ".."}:
        return _t("config_task_name_error_task_name_cannot")
    if len(value) > 120:
        return _t("config_task_name_error_task_name_cannot_exceed_120_characters")
    return None


def validate_config(
    config: Mapping[str, Any], *,
    evaluation_only: bool = False,
) -> list[str]:
    errors: list[str] = []
    task_name_error = _task_name_error(config.get("task", {}).get("name"))
    if task_name_error:
        errors.append(task_name_error)
    task_type = config.get("task", {}).get("type")
    if task_type not in {"single_label", "multi_label"}:
        errors.append(_t("config_validate_config_task_type_must_single_label_multi_label"))
    if not evaluation_only:
        for key in ("train_path", "validation_path"):
            if not config.get("data", {}).get(key):
                errors.append(_t("config_validate_config_data_cannot_empty", p0=f'{key}'))
    fmt = config.get("data", {}).get("input_format")
    if fmt not in {"BF", "BLD", "BCHW"}:
        errors.append(_t("config_validate_config_data_input_format_must_bf_bld_bchw"))
    errors.extend(validate_model_configuration(config, fmt))
    errors.extend(validate_loss_training_configuration(config, task_type, get_value))
    errors.extend(validate_evaluation_configuration(config, task_type))
    errors.extend(validate_optimizer_runtime_configuration(config))
    try:
        validate_visual_style(config.get("visualization", {}).get("style"))
    except ConfigError as exc:
        errors.append(str(exc))
    return errors


# ==========================
# Configuration persistence and lifecycle management
#
# Serialize configurations deterministically, persist confirmed tasks
# atomically, and expose searchable parameter metadata.
# ==========================
def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    raise TypeError(type(value).__name__)


def config_bytes(config: Mapping[str, Any]) -> bytes:
    from common.configuration import public_training_config
    return (
        json.dumps(
            public_training_config(config), ensure_ascii=False, indent=2, sort_keys=True, default=_json_default
        )
        + "\n"
    ).encode("utf-8")


_PARAMETER_KIND_HELP_KEYS = {
    "str": "config_parameter_kind_text",
    "str_or_null": "config_parameter_kind_text",
    "path": "config_parameter_kind_path",
    "path_or_null": "config_parameter_kind_path",
    "bool": "config_parameter_kind_boolean",
    "int": "config_parameter_kind_integer",
    "int_or_null": "config_parameter_kind_integer",
    "float": "config_parameter_kind_decimal",
    "float_or_null": "config_parameter_kind_decimal",
    "choice": "config_parameter_kind_choice",
    "choice_or_null": "config_parameter_kind_choice",
    "int_or_pair": "config_parameter_kind_integer_pair",
    "int_or_pair_or_null": "config_parameter_kind_integer_pair",
    "int_list": "config_parameter_kind_list",
    "int_list_allow_empty": "config_parameter_kind_list",
    "float_list": "config_parameter_kind_list",
    "float_list_or_null": "config_parameter_kind_list",
    "str_list": "config_parameter_kind_list",
    "mapping": "config_parameter_kind_mapping",
    "mapping_or_null": "config_parameter_kind_mapping",
    "mapping_list": "config_parameter_kind_list",
    "mapping_list_or_null": "config_parameter_kind_list",
    "json": "config_parameter_kind_json",
}


def _field_description(path: str) -> str:
    description = FIELD_SPECS[path].description
    try:
        return _t(description)
    except KeyError:
        return description


class ConfigManager:
    """Create, validate, freeze, and atomically persist task configurations.

    Parameters
    ----------
    project_root : path-like
        Project directory containing the fixed model file and default outputs.

    Notes
    -----
    The manager is the single authority for configuration mutation. Both the
    interactive wizard and command-line overrides call the same validators,
    preventing one interface from accepting values rejected by another.
    """

    def __init__(self, project_root: str | os.PathLike[str]):
        self.project_root = Path(project_root).resolve()
        self.config_dir = self.project_root / "configs"

    def initial(self) -> dict[str, Any]:
        return default_config(self.project_root)

    def draft_path(self, config: Mapping[str, Any]) -> Path:
        return (Path(config["paths"]["output_dir"]) / "paraDict.pt").resolve()

    def temporary_path(self, prefix: str = "task") -> Path:
        stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return (
            Path(tempfile.gettempdir())
            / f"landmark_classification_interpretation_{prefix}_{os.getpid()}_{stamp}.json"
        ).resolve()

    def save(
        self,
        config: MutableMapping[str, Any],
        path: str | os.PathLike[str] | None = None,
    ) -> Path:
        config.get("evaluation", {}).pop("save_predictions", None)
        normalize_paths(config)
        config.setdefault("draft_state", {})["updated_at"] = (
            _dt.datetime.now().isoformat(timespec="seconds")
        )
        target = Path(path).resolve() if path is not None else self.draft_path(config)
        if target.suffix.lower() == '.pt':
            from common.configuration import save_model_parameters
            save_model_parameters(target, config, engine='sequence')
        else:
            atomic_write_bytes(target, config_bytes(config))
        loaded = self.load(target)
        if config_bytes(loaded) != config_bytes(config):
            raise ConfigError(_t("config_save_configuration_changed_when_re_read_after_writing", p0=f'{target}'))
        return target

    def load(self, path: str | os.PathLike[str]) -> dict[str, Any]:
        source = Path(path).resolve()
        try:
            from common.configuration import read_task_config
            payload = read_task_config(source)
        except Exception as exc:
            raise ConfigError(_t("config_load_could_not_read_configuration_file", p0=f'{source}', p1=format_exception(exc))) from exc
        if not isinstance(payload, dict):
            raise ConfigError(_t("config_load_configuration_top_level_must_json_object"))
        payload.get("evaluation", {}).pop("save_predictions", None)
        from common.configuration import expand_training_config
        return expand_training_config(payload, self.project_root)

    def freeze(
        self,
        config: MutableMapping[str, Any],
        path: str | os.PathLike[str] | None = None,
        *, evaluation_only: bool = False,
    ) -> Path:
        errors = validate_config(config, evaluation_only=evaluation_only)
        if errors:
            raise ConfigError(_t("config_freeze_configuration_cannot_finalized") + "\n- ".join(errors))
        config["draft_state"]["validation_status"] = "passed"
        config["draft_state"]["validation_error"] = None
        return self.save(config, path)

    # External overrides and key-value files share one validated mutation path.
    def apply_overrides(
        self, config: Mapping[str, Any], overrides: Iterable[str]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        candidate = copy.deepcopy(config)
        changes: list[dict[str, Any]] = []
        for text in overrides:
            path, value = parse_override(text)
            spec = FIELD_SPECS.get(re.sub(r"\[\d+\]", "", path))
            if spec is None:
                suggestions = self.find(path.split(".")[-1])[:5]
                suffix = _t("config_apply_overrides_could", p0=f"{', '.join(suggestions)}") if suggestions else ""
                raise ConfigError(_t("config_apply_overrides_unknown_non_editable_parameter", p0=f'{path}', p1=f'{suffix}'))
            if not spec.editable:
                raise ConfigError(_t("config_apply_overrides_parameter_cannot_changed_directly", p0=f'{path}'))
            if "[" in path and spec.kind in {
                "int_list",
                "str_list",
                "mapping_list_or_null",
            }:
                element_kind = {
                    "int_list": "int",
                    "str_list": "str",
                    "mapping_list_or_null": "mapping_or_null",
                }[spec.kind]
                _check_kind(dataclasses.replace(spec, kind=element_kind), value)
                if (
                    re.sub(r"\[\d+\]", "", path)
                    in {
                        "model.cnn.channels",
                        "model.cnn.kernel_sizes",
                        "model.cnn.strides",
                    }
                    and int(value) <= 0
                ):
                    raise ConfigError(_t("config_apply_overrides_must_positive_integer", p0=f'{path}'))
                if (
                    re.sub(r"\[\d+\]", "", path) == "model.cnn.kernel_sizes"
                    and int(value) % 2 == 0
                ):
                    raise ConfigError(_t("config_apply_overrides_must_positive_odd", p0=f'{path}'))
            else:
                self.validate_entry(path, value, candidate)
            if (path == "visualization.auto_layout"
                    and "auto_layout" not in candidate.get("visualization", {})):
                candidate.setdefault("visualization", {})["auto_layout"] = (
                    default_config(self.project_root)["visualization"]["auto_layout"]
                )
            if path.startswith("visualization.style."):
                candidate.setdefault("visualization", {})["style"] = visual_style_with_defaults(
                    candidate.get("visualization", {}).get("style"))
            old = copy.deepcopy(get_value(candidate, path))
            set_value(candidate, path, value)
            changes.append(
                {"path": path, "old": old, "new": copy.deepcopy(value), "source": text}
            )
        changed_paths = {row["path"] for row in changes}
        if "training.physical_batch_size" in changed_paths:
            old_evaluation_batch = candidate["training"].get("evaluation_batch_size")
            candidate["training"]["evaluation_batch_size"] = candidate["training"][
                "physical_batch_size"
            ]
            changes.append(
                {
                    "path": "training.evaluation_batch_size",
                    "old": old_evaluation_batch,
                    "new": candidate["training"]["evaluation_batch_size"],
                    "source": "derived from common.training.physical_batch_size",
                }
            )
        errors = validate_config(candidate)
        candidate["draft_state"]["pending_overrides"] = changes
        candidate.setdefault("provenance", {}).setdefault("overrides", []).extend(
            changes
        )
        if config.get("draft_state", {}).get("validation_status") == "passed" and errors:
            raise ConfigError(_t("config_apply_overrides_invalid_configuration_after_modification") + "\n- ".join(errors))
        return candidate, changes

    def apply_set_file(
        self, config: Mapping[str, Any], path: str | os.PathLike[str]
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        lines = []
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#"):
                lines.append(line)
        return self.apply_overrides(config, lines)


    # Parameter discovery and help reuse the same FieldSpec registry.
    def list_settable(self, prefix: str = "") -> list[str]:
        return sorted(
            path
            for path, spec in FIELD_SPECS.items()
            if spec.editable and (not prefix or path.startswith(prefix))
        )

    def find(self, text: str) -> list[str]:
        needle = text.lower().strip()
        return [
            path
            for path in self.list_settable()
            if needle in path.lower() or needle in _field_description(path).lower()
        ]

    def describe(self, path: str, config: Mapping[str, Any] | None = None) -> str:
        base = re.sub(r"\[\d+\]", "", path)
        spec = FIELD_SPECS.get(base)
        if spec is None:
            suggestions = self.find(path.split(".")[-1])[:5]
            raise ConfigError(
                _t("config_describe_unknown_parameter", p0=f'{path}')
                + (_t("config_apply_overrides_could", p0=f"{', '.join(suggestions)}") if suggestions else "")
            )
        kind_label = _t(_PARAMETER_KIND_HELP_KEYS.get(spec.kind, "config_parameter_kind_json"))
        lines = [_t("config_describe_parameter", p0=f'{path}'), _t("config_describe_type", p0=kind_label), _t("config_describe_description", p0=_field_description(base))]
        current_config = self.initial() if config is None else config
        try:
            current = get_value(current_config, path)
        except ConfigError:
            current = None
        lines.append(_t("config_describe_current_value", p0=json.dumps(display_path(current), ensure_ascii=False)))
        if spec.choices:
            lines.append(_t("config_describe_optional") + " / ".join(map(str, spec.choices)))
        if spec.minimum is not None or spec.maximum is not None:
            lines.append(
                _t("config_describe_range", p0=f"{(spec.minimum if spec.minimum is not None else '-∞')}", p1=f"{(spec.maximum if spec.maximum is not None else '+∞')}")
            )
        if spec.example:
            lines.append(_t("config_describe_example", p0=f'{spec.example}'))
        if spec.editable:
            lines.append(_t("config_describe_command_line", p0=f'{path}'))
        if spec.kind in {"path", "path_or_null"}:
            lines.extend(("", _directory_location_help()))
        return "\n".join(lines)

    def validate_entry(self, path: str, value: Any, config: Mapping[str, Any]) -> None:
        base = re.sub(r"\[\d+\]", "", path)
        spec = FIELD_SPECS.get(base)
        if spec is None:
            raise ConfigError(_t("config_validate_entry_unknown_configuration_item", p0=f'{path}'))
        _check_kind(spec, value)
        if path == "visualization.style":
            validate_visual_style(value)
        elif path.startswith("visualization.style."):
            _, _, group, key = path.split(".")
            validate_visual_style({group: {key: value}})
        if path in {
            "model.cnn.channels",
            "model.cnn.kernel_sizes",
            "model.cnn.strides",
        }:
            if any(int(item) <= 0 for item in value):
                raise ConfigError(_t("config_validate_entry_every_value_must_positive_integer", p0=f'{path}'))
        if path == "model.cnn.kernel_sizes" and any(
            int(item) % 2 == 0 for item in value
        ):
            raise ConfigError(_t("config_validate_entry_every_kernel_model_cnn_kernel_sizes_must"))
        if path == "runtime.device":
            if not isinstance(value, str) or not value.strip() or "," in value:
                raise ConfigError(_t("config_validate_entry_runtime_device_accepts_auto_cpu_one_device"))
        if path == "paths.output_dir":
            resolved = Path(str(value)).expanduser().resolve()
            if resolved in {
                Path(resolved.anchor).resolve(),
                Path.home().resolve(),
                Path(config["paths"]["project_root"]).resolve(),
                Path(config["paths"]["project_root"]).resolve().parent,
            }:
                raise ConfigError(_t("config_validate_entry_unsafe_directory_cannot_used_as_task_output", p0=f'{resolved}'))

    @staticmethod
    def diff(left: Any, right: Any, prefix: str = "") -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            for key in sorted(set(left) | set(right)):
                path = f"{prefix}.{key}" if prefix else str(key)
                if key not in left:
                    rows.append({"path": path, "old": None, "new": right[key]})
                elif key not in right:
                    rows.append({"path": path, "old": left[key], "new": None})
                else:
                    rows.extend(ConfigManager.diff(left[key], right[key], path))
        elif left != right:
            rows.append({"path": prefix, "old": left, "new": right})
        return rows


# ==========================
# Shared interactive primitives
#
# Provide reversible text, yes/no, choice, path, and typed parameter readers
# used by every interactive workflow in this module.
# ==========================
class BackRequested(Exception):
    """Signal that the user requested the previous interactive step."""


@contextlib.contextmanager
def _progress(message: str):
    started = time.monotonic()
    print(_t("config_progress_processing", p0=f'{message}'), flush=True)
    try:
        yield
    except BaseException:
        print(
            _t("config_progress_processing_failed_elapsed_s", p0=f'{message}', p1=f'{time.monotonic() - started:.1f}'),
            flush=True,
        )
        raise
    else:
        print(
            _t("config_progress_processing_complete_took_s", p0=f'{message}', p1=f'{time.monotonic() - started:.1f}'),
            flush=True,
        )


def _print_help_panel(title, body):
    from common.cli_help import print_help_panel
    print_help_panel(title, body)


def _resolve_help_text(value: str | Callable[[], str] | None, fallback: str) -> str:
    if value is None:
        return fallback
    return value() if callable(value) else value


def _directory_location_help() -> str:
    return _t("config_directory_location_help_current_location", p0=str(Path.cwd().resolve()))


def _resolve_task_output_directory(value: str) -> Path:
    return Path(value).expanduser().resolve()


_PARAMETER_TITLES = {
    "task.type": ("config_module_task_type", "TASK TYPE"),
    "data.train_path": ("config_module_training_set_file", "TRAIN FILE"),
    "data.validation_path": ("config_module_validation_set_file", "VALIDATION FILE"),
    "data.test_path": ("config_module_test_set_file", "TEST FILE"),
    "paths.output_dir": ("config_module_output_directory", "OUTPUT DIRECTORY"),
    "data.input_format": ("config_module_data_format", "INPUT FORMAT"),
    "data.label_names": ("config_module_label_names", "LABEL NAMES"),
    "data.normalization": ("config_module_numeric_normalization", "NORMALIZATION"),
    "data.nan_policy": ("config_module_non_finite_value_handling", "NON-FINITE VALUES"),
    "model.type": ("config_module_model_type", "MODEL TYPE"),
    "model.cnn.channels": ("config_module_cnn_channels", "CNN CHANNELS"),
    "model.cnn.kernel_sizes": ("config_module_cnn_kernel_sizes", "CNN KERNEL SIZES"),
    "model.cnn.strides": ("config_module_cnn_strides", "CNN STRIDES"),
    "model.common.kernel": ("config_module_landmark_kernel", "LANDMARK KERNEL"),
    "model.common.activation": ("config_module_landmark_activation", "LANDMARK ACTIVATION"),
    "model.common.activation_dim": ("config_module_activation_dimension", "ACTIVATION DIMENSION"),
    "model.common.pool": ("config_module_landmark_pooling", "LANDMARK POOL"),
    "model.common.use_w": ("config_module_landmark_weight", "LANDMARK WEIGHT"),
    "optimizer.type": ("config_module_optimizer", "OPTIMIZER"),
    "scheduler.type": ("config_module_learning_rate_scheduler", "SCHEDULER"),
    "training.epochs": ("config_module_training_epochs", "EPOCHS"),
    "training.seed": ("config_module_random_seed", "SEED"),
    "runtime.device": ("config_module_run_device", "DEVICE"),
    "runtime.precision": ("config_module_compute_precision", "PRECISION"),
    "runtime.compile.mode": ("config_module_model_compilation", "TORCH COMPILE"),
    "evaluation.threshold.mode": ("config_module_prediction_threshold_rule", "THRESHOLD MODE"),
    "evaluation.threshold.value": ("config_module_prediction_threshold", "THRESHOLD"),
    "output.save_process_checkpoints": ("config_module_save_intermediate_models", "PROCESS CHECKPOINTS"),
}


def _parameter_title(path: str, prompt: str) -> str:
    base = re.sub(r"\[\d+\]", "", path)
    if base in _PARAMETER_TITLES:
        title_key, english = _PARAMETER_TITLES[base]
        localized = _t(title_key)
    else:
        localized = re.sub(
            _t("config_parameter_title_select_select_enter_enter_whether_enable_save"),
            "",
            prompt.strip(),
        ).strip().rstrip("：:？?") or prompt.strip().rstrip("：:？?")
        english = base.rsplit(".", 1)[-1].replace("_", " ").upper()
    return localized if get_language() == "en" else f"{localized} ({english})"


def _input_question(path: str, prompt: str) -> str:
    questions = {
        "data.train_path": _t("config_input_question_drag_enter_training_set_file_path"),
        "data.validation_path": _t("config_input_question_drag_enter_validation_set_file_path"),
        "data.test_path": _t("config_input_question_drag_enter_test_set_file_path"),
        "paths.output_dir": _t("config_input_question_enter_task_output_directory_path"),
        "data.label_names": _t("config_input_question_enter_list_label_names"),
    }
    if path in questions:
        return questions[path]
    label = prompt.strip().rstrip("：:")
    if label.startswith(_t("config_input_question_message")) or label.endswith(("？", "?")):
        return label
    return _t("config_input_question_enter", p0=f'{label}')


def _read_text(
    prompt: str,
    *,
    default: str | None = None,
    allow_empty: bool = False,
    allow_back: bool = True,
    help_title: str | None = None,
    help_text: str | Callable[[], str] | None = None,
    input_hint: str | None = None,
    parameter_kind: str | None = None,
) -> str:
    input_hint = _t("config_read_text_text") if input_hint is None else input_hint
    requirement = _t("config_read_text_leave_empty") if allow_empty or default is not None else _t("config_read_text_required")
    print(f"\n--- {prompt} ---")
    details = [input_hint, requirement]
    if default is not None:
        shown = display_path(default) if default else _t("config_read_text_empty")
        details.append(_t("config_read_text_current_value_press_enter_keep_it", p0=f'{shown}'))
    if prompt.startswith(_t("config_read_text_enter")):
        question = prompt
    elif prompt.startswith(_t("config_read_text_select")):
        question = _t("config_read_text_select_2", p0=prompt[len(_t("config_read_text_select")):])
    else:
        question = _t("config_input_question_enter", p0=f'{prompt}')
    print(_t("ui_prompt_details", question=question, details=_t("ui_detail_separator").join(details)))
    if allow_back:
        print_menu(_t("config_read_text_b_back_parameter_help") + "\n")
    while True:
        raw = input(">> ").strip()
        if allow_back and raw.lower() in {"b", "back", _t("config_read_text_message"), _t("config_read_text_message_2")}:
            raise BackRequested
        if raw == "?":
            fallback = _t("config_read_text_current_input", p0=f'{prompt}') + (
                _t("config_read_text_enter_text_leave_blank") if allow_empty else _t("config_read_text_enter_non_empty_text")
            )
            body = _resolve_help_text(help_text, fallback)
            if parameter_kind == "path":
                description = body or fallback
                body = "\n".join((
                    _t("config_describe_parameter", p0=prompt),
                    _t("config_describe_type", p0=_t("config_parameter_kind_path")),
                    _t("config_describe_description", p0=description),
                    _t("config_describe_current_value", p0=json.dumps(display_path(default), ensure_ascii=False)),
                    "",
                    _directory_location_help(),
                ))
            elif _t("config_read_text_directory").lower() in input_hint.lower():
                location = _directory_location_help()
                body = f"{body}\n\n{location}" if body else location
            _print_help_panel(
                help_title or _t("config_read_text_current_input_instructions"),
                body,
            )
            continue
        if not raw and default is not None:
            return default
        if raw or allow_empty:
            return raw
        print(_t("config_read_text_field_cannot_empty"))


def _read_existing_file(
    prompt: str,
    *,
    default: str | os.PathLike[str] | None = None,
    required: bool = True,
) -> Path | None:
    default_text = str(default) if default else None
    while True:
        raw = _read_text(
            prompt,
            default=default_text,
            allow_empty=not required,
            input_hint=_t("config_read_existing_file_file_path"),
            parameter_kind="path",
        )
        if not raw and not required:
            return None
        candidate = Path(raw).expanduser().resolve()
        if candidate.is_file():
            return candidate
        print(_t("config_read_existing_file_file_does_not_exist_enter_another_path", p0=f'{candidate}'))


def _yes_no(
    prompt: str,
    default: bool = False,
    *,
    allow_back: bool = True,
    help_title: str | None = None,
    help_text: str | Callable[[], str] | None = None,
    title: str | None = None,
) -> bool:
    print(f"\n--- {title or prompt.rstrip('？?')} ---")
    print(_t("config_yes_no_y_n_default", p0=f"{prompt.rstrip('：:')}", p1=_t("ui_yes") if default else _t("ui_no")))
    if allow_back:
        print_menu(_t("config_read_text_b_back_parameter_help") + "\n")
    while True:
        value = input(">> ").strip().lower()
        if allow_back and value in {"b", "back", _t("config_read_text_message"), _t("config_read_text_message_2")}:
            raise BackRequested
        if value == "?":
            fallback = (
                _t("config_yes_no_current_question_enter_y_yes_n_no", p0=f'{prompt}')
            )
            _print_help_panel(
                help_title or _t("config_yes_no_current_selection_description"),
                _resolve_help_text(help_text, fallback),
            )
            continue
        if not value:
            return default
        if value in {"y", "yes", "1", "true", _t("config_yes_no_message")}:
            return True
        if value in {"n", "no", "0", "false", _t("config_yes_no_message_2")}:
            return False
        print(_t("config_yes_no_enter_y_n"))


def _choice(
    prompt: str,
    choices: Sequence[tuple[str, str]],
    default: str | None = None,
    *,
    allow_back: bool = True,
    help_title: str | None = None,
    help_text: str | Callable[[], str] | None = None,
    title: str | None = None,
    show_title: bool = True,
    section_titles: Mapping[int, str] | None = None,
) -> str:
    display_rows: list[tuple[str, str, str]] = []
    for index, (value, label) in enumerate(choices, 1):
        display_key = value if not allow_back and value in {"l", "q"} else str(index)
        display_rows.append((display_key, value, label))
    display_map = {key: value for key, value, _label in display_rows}

    if show_title:
        print(f"\n--- {title or prompt} ---")
    if title:
        if prompt.startswith(_t("config_choice_select")):
            question = prompt
        elif prompt.startswith(_t("config_read_text_select")):
            question = _t("config_read_text_select_2", p0=prompt[len(_t("config_read_text_select")):])
        elif prompt.startswith(_t("config_choice_would_you_like")) or prompt.endswith(("？", "?")):
            question = prompt
        else:
            question = _t("config_read_text_select_2", p0=f'{prompt}')
        print(_t("ui_prompt_colon", question=question.rstrip('：:')))
    menu_rows = []
    for index, (display_key, value, label) in enumerate(display_rows, 1):
        if section_titles and index in section_titles:
            menu_rows.append("\n" + _t("ui_prompt_colon", question=section_titles[index]))
        suffix = _t("config_choice_default") if value == default else ""
        menu_rows.append((display_key, f"{label} {suffix}".rstrip()))
    if allow_back:
        menu_rows.append(_t("config_choice_b_back_parameter_help"))
    print_menu(menu_rows)
    print()
    while True:
        raw = input(_t("config_choice_select_2") if show_title else _t("config_choice_choose")).strip()
        if allow_back and raw.lower() in {"b", "back", _t("config_read_text_message"), _t("config_read_text_message_2")}:
            raise BackRequested
        if raw == "?":
            option_lines = [_t("config_choice_available_options")]
            for index, (display_key, value, label) in enumerate(display_rows, 1):
                if section_titles and index in section_titles:
                    option_lines.append("\n" + _t("ui_prompt_colon", question=section_titles[index]))
                default_note = _t("config_choice_default") if value == default else ""
                option_lines.append(
                    _t("config_choice_configuration_value", p0=f'{display_key}', p1=f'{label}', p2=f'{value}', p3=f'{default_note}').rstrip()
                )
            fallback = _t("config_choice_current_selection", p0=f'{prompt}')
            body = _resolve_help_text(help_text, fallback)
            _print_help_panel(
                help_title or _t("config_yes_no_current_selection_description"),
                body + "\n\n" + "\n".join(option_lines),
            )
            continue
        if not raw and default is not None:
            return default
        if raw in display_map:
            return display_map[raw]
        if raw in {value for value, _ in choices}:
            return raw
        print(_t("config_choice_invalid_selection"))


def _render(value: Any) -> str:
    value = display_path(value)
    return (
        json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
    )


def _render_parameter_group(values: Mapping[str, Any]) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in values.items())


def _parse_parameter_group(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ConfigError(_t("config_parse_parameter_group_malformed_json_object", p0=format_exception(exc))) from exc
        if not isinstance(parsed, dict):
            raise ConfigError(_t("config_parse_parameter_group_parameter_group_must_json_object"))
        return parsed
    try:
        expression = ast.parse(f"_group({stripped})", mode="eval").body
    except SyntaxError as exc:
        raise ConfigError(_t("config_parse_parameter_group_parameter_group_malformed", p0=(format_exception(exc) if get_language() == 'cn' else exc.msg))) from exc
    if (
        not isinstance(expression, ast.Call)
        or not isinstance(expression.func, ast.Name)
        or expression.func.id != "_group"
        or expression.args
    ):
        raise ConfigError(_t("config_parse_parameter_group_use_group_format_key_value_key_value"))
    values: dict[str, Any] = {}
    for keyword in expression.keywords:
        if keyword.arg is None:
            raise ConfigError(_t("config_parse_parameter_group_parameter_groups_do_not_support_expansion"))
        if keyword.arg in values:
            raise ConfigError(_t("config_parse_parameter_group_duplicate_parameter", p0=f'{keyword.arg}'))
        try:
            values[keyword.arg] = ast.literal_eval(keyword.value)
        except (ValueError, TypeError) as exc:
            raise ConfigError(
                _t("config_parse_parameter_group_must_number_boolean_string_list_mapping", p0=f'{keyword.arg}')
            ) from exc
    if not values:
        raise ConfigError(_t("config_parse_parameter_group_parameter_group_cannot_empty"))
    return values


def _print_parameter_help(
    manager: ConfigManager,
    path: str,
    config: Mapping[str, Any] | None = None,
) -> None:
    body = manager.describe(path, config)
    _print_help_panel(_t("config_print_parameter_help_parameter_help", p0=f'{path}'), body)


# ==========================
# Validated parameter entry
#
# Present one field or coherent parameter group, validate each submitted value
# immediately and support backward navigation without writing draft files.
# ==========================
class Wizard:
    """Collect validated configuration values in memory.

    Parameters
    ----------
    manager : ConfigManager
        Validation authority for the active configuration.
    config : mutable mapping
        In-memory configuration updated after every accepted answer.
    path : Path
        Reserved configuration path used only after execution is confirmed.

    Notes
    -----
    A field is never deferred for end-of-wizard validation. Invalid input is
    reported at the point of entry, while ``b`` raises :class:`BackRequested`
    so the enclosing flow can return to the preceding logical step.
    """

    def __init__(
        self, manager: ConfigManager, config: MutableMapping[str, Any], path: Path,
    ):
        self.manager, self.config, self.path = manager, config, path

    def save(self, successful_step: str | None = None) -> None:
        if successful_step:
            state = self.config["draft_state"]
            if successful_step not in state["completed_steps"]:
                state["completed_steps"].append(successful_step)
            state["last_successful_step"] = successful_step

    def put(self, path: str, value: Any) -> Any:
        self.manager.validate_entry(path, value, self.config)
        set_value(self.config, path, value)
        self.config["draft_state"]["current_step"] = path
        self.save()
        return value

    def ask(
        self,
        path: str,
        prompt: str,
        *,
        default: Any = None,
        parser=parse_value,
        allow_empty: bool = False,
        input_hint: str | None = None,
        validator: Callable[[Any], None] | None = None,
    ) -> Any:
        current = get_value(self.config, path)
        if default is None:
            default = current
        base = re.sub(r"\[\d+\]", "", path)
        spec = FIELD_SPECS.get(base)
        print(f"\n--- {_parameter_title(path, prompt)} ---")
        hint = input_hint
        if spec is not None:
            format_hints = {
                "str": _t("config_read_text_text"),
                "path": _t("config_ask_path"),
                "path_or_null": _t("config_ask_path"),
                "int": _t("config_ask_integer"),
                "float": _t("config_ask_value"),
                "int_or_null": _t("config_ask_integer_leave_blank_auto_off"),
                "float_or_null": _t("config_ask_numeric_value_leave_blank_auto_off"),
                "int_or_pair": _t("config_ask_integer_json_list_two_integers_e_g"),
                "int_or_pair_or_null": _t("config_ask_integer_json_list_two_integers_may_left"),
                "int_list": _t("config_ask_json_integer_list_e_g_1_1"),
                "int_list_allow_empty": _t("config_ask_json_integer_list_e_g_10_20"),
                "float_list": _t("config_ask_list_json_values_e_g_0_9"),
                "float_list_or_null": _t("config_ask_json_numeric_list_may_left_blank"),
                "str_list": _t("config_ask_json_string_list_example_norm_mi"),
                "mapping": _t("config_ask_json_object_e_g_key_value"),
                "mapping_or_null": _t("config_ask_json_object_e_g_key_value"),
                "mapping_list_or_null": _t("config_ask_json_object_list"),
                "mapping_list": _t("config_ask_list_json_objects_enter"),
                "json": _t("config_ask_valid_json_value"),
            }
            hint = input_hint or format_hints.get(spec.kind)
        details = [hint] if hint else []
        if default is not None:
            details.append(_t("config_read_text_current_value_press_enter_keep_it", p0=f'{_render(default)}'))
        elif allow_empty:
            details.append(_t("config_read_text_leave_empty"))
        else:
            details.append(_t("config_read_text_required"))
        print(_t("ui_prompt_details", question=_input_question(path, prompt), details=_t("ui_detail_separator").join(details)))
        print_menu(_t("config_read_text_b_back_parameter_help") + "\n")
        while True:
            raw = input(">> ").strip()
            if raw.lower() in {"b", "back", _t("config_read_text_message"), _t("config_read_text_message_2")}:
                raise BackRequested
            if raw == "?":
                try:
                    help_body = self.manager.describe(path, self.config)
                    _print_help_panel(_t("config_print_parameter_help_parameter_help", p0=f'{path}'), help_body)
                except ConfigError as exc:
                    print(exc)
                continue
            if not raw:
                value = default
                if value is None and not allow_empty:
                    print(_t("config_read_text_field_cannot_empty"))
                    continue
            else:
                try:
                    value = parser(raw)
                except Exception as exc:
                    self._save_invalid(path, raw, exc)
                    print(_t("config_ask_input_error", p0=format_exception(exc)))
                    continue
            try:
                self.manager.validate_entry(path, value, self.config)
                if validator is not None:
                    validator(value)
                set_value(self.config, path, value)
                self.config["draft_state"]["current_step"] = path
                self.save()
                return value
            except Exception as exc:
                self._save_invalid(path, raw, exc)
                print(_t("config_ask_input_failed_validation_re_enter", p0=format_exception(exc)))

    def choose(
        self,
        path: str,
        prompt: str,
        choices: Sequence[tuple[str, str]],
        default: str | None = None,
    ) -> str:
        return _choice(
            prompt,
            choices,
            default,
            help_title=_t("config_print_parameter_help_parameter_help", p0=f'{path}'),
            help_text=lambda: self.manager.describe(path, self.config),
            title=_parameter_title(path, prompt),
        )

    def confirm(self, path: str, prompt: str, default: bool = False) -> bool:
        return _yes_no(
            prompt,
            default,
            help_title=_t("config_print_parameter_help_parameter_help", p0=f'{path}'),
            help_text=lambda: self.manager.describe(path, self.config),
            title=_parameter_title(path, prompt),
        )

    def ask_group(
        self,
        title: str,
        fields: Sequence[tuple[str, str]],
        *,
        validator: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        current = {name: get_value(self.config, path) for name, path in fields}
        allowed = set(current)
        scope_parts = fields[0][1].split(".")
        scope = " ".join(
            scope_parts[:2] if scope_parts[0] == "model" else scope_parts[:1]
        )
        print(_t('runtime_experiment_config_1877', title=title, p1=scope.upper()))
        print(_t("config_ask_group_enter_parameters_change_as_key_value_pairs"))
        print(_t("config_ask_group_current", p0=f'{_render_parameter_group(current)}'))
        print_menu(_t("config_read_text_b_back_parameter_help") + "\n")
        while True:
            raw = input(">> ").strip()
            if raw.lower() in {"b", "back", _t("config_read_text_message"), _t("config_read_text_message_2")}:
                raise BackRequested
            if raw == "?":
                descriptions = []
                for name, path in fields:
                    lines = self.manager.describe(path, self.config).splitlines()
                    descriptions.append(
                        _t("config_ask_group_parameters", p0=f'{name}')
                        + "\n".join(
                            f"  {line}" for line in lines if not line.startswith(_t("config_ask_group_parameter"))
                        )
                    )
                _print_help_panel(
                    _t("config_print_parameter_help_parameter_help", p0=f'{title}'),
                    _t("config_ask_group_enter_one_more_key_value_unwritten_parameters")
                    + "\n\n".join(descriptions),
                )
                continue
            try:
                updates = {} if not raw else _parse_parameter_group(raw)
                unknown = sorted(set(updates) - allowed)
                if unknown:
                    raise ConfigError(
                        _t("config_ask_group_parameters_not_belonging_available_parameters", p0=f'{title}', p1=f"{', '.join(unknown)}", p2=f"{', '.join(current)}")
                    )
                merged = {**current, **updates}
                candidate = copy.deepcopy(self.config)
                for name, path in fields:
                    value = merged[name]
                    self.manager.validate_entry(path, value, candidate)
                    set_value(candidate, path, value)
                if validator is not None:
                    validator(merged)
                for name, path in fields:
                    set_value(self.config, path, merged[name])
                self.config["draft_state"]["current_step"] = ",".join(
                    path for _name, path in fields
                )
                self.save()
                return merged
            except Exception as exc:
                self._save_invalid(
                    ",".join(path for _name, path in fields), raw, exc
                )
                print(_t("config_ask_input_failed_validation_re_enter", p0=format_exception(exc)))

    def ask_path(self, path: str, prompt: str, *, required: bool) -> str | None:
        while True:
            value = self.ask(
                path,
                prompt,
                allow_empty=not required,
                input_hint=_t("config_ask_path_file_path_supported_formats_include_pt_npy"),
            )
            if value in {None, ""} and not required:
                set_value(self.config, path, None)
                self.save()
                return None
            resolved = Path(str(value)).expanduser().resolve()
            if not resolved.is_file():
                exc = FileNotFoundError(resolved)
                self._save_invalid(path, value, exc)
                print(_t("config_ask_path_file_does_not_exist", p0=f'{resolved}'))
                continue
            set_value(self.config, path, relative_path(resolved))
            self.save()
            return str(resolved)

    def _save_invalid(self, path: str, value: Any, exc: BaseException) -> None:
        state = self.config["draft_state"]
        state["last_invalid_input"] = {
            "path": path,
            "value": value,
            "error": f"{type(exc).__name__}: {exc}",
        }
        state["validation_status"] = "failed"
        state["validation_error"] = str(exc)


# ==========================
# Key-value configuration editor
#
# Search parameters, stage multiple overrides, preview changes, undo edits,
# and apply the complete batch only after cross-field validation succeeds.
# ==========================
def _print_settable_keys(
    manager: ConfigManager,
    config: Mapping[str, Any],
    prefix: str = "",
) -> None:
    print(_settable_keys_text(manager, config, prefix))


def _settable_keys_text(
    manager: ConfigManager,
    config: Mapping[str, Any],
    prefix: str = "",
) -> str:
    """Format editable parameters for both catalog panels and editor commands."""
    from common.cli_help import indent_help_text
    keys = manager.list_settable(prefix)
    if not keys:
        return _t("config_print_settable_keys_no_matching_editable_parameters", p0=f"{prefix or _t('ui_all')}")
    lines = [_t("config_print_settable_keys_editable_parameters", p0=f'{len(keys)}')]
    current_section = None
    for key in keys:
        section = key.split(".", 1)[0]
        if section != current_section:
            current_section = section
            lines.extend(("", f"[{_t('config_help_parameter_group_' + section)}]"))
        spec = FIELD_SPECS[re.sub(r"\[\d+\]", "", key)]
        try:
            value = _render(get_value(config, key))
        except ConfigError:
            value = _t("config_print_settable_keys_not_available")
        lines.append(f"- {key} = {value}")
        kind_label = _t(_PARAMETER_KIND_HELP_KEYS.get(spec.kind, "config_parameter_kind_json"))
        lines.append(indent_help_text(_t("config_print_settable_keys_type", p0=kind_label, p1=_field_description(key)).lstrip()))
        if spec.example:
            lines.append(indent_help_text(_t("config_print_settable_keys_example", p0=f'{spec.example}').lstrip()))
        lines.append(indent_help_text(_t("config_print_settable_keys_cli", p0=f'{key}').lstrip()))
    return "\n".join(lines)


# ==========================
# Task-aware metric selection and custom components
#
# Expose only metrics valid for the selected task type and audit user-provided
# Python components before storing import specifications in the configuration.
# ==========================
def _select_metrics(task_type: str) -> list[str]:
    defaults = default_metrics(task_type)
    if _yes_no(
        _t("config_select_metrics_use_default_core_metrics", p0=f'{defaults}'),
        True,
        title=_t("config_select_metrics_core_evaluation_metrics_core_metrics"),
    ):
        return defaults
    if task_type == "single_label":
        available = [
            "accuracy",
            "balanced_accuracy",
            "mcc",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
            "macro_auc",
            "micro_auc",
            "macro_ap",
            "micro_ap",
            "confusion_matrix",
            "per_class",
        ]
    else:
        available = [
            "macro_auc",
            "micro_auc",
            "macro_ap",
            "micro_ap",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "micro_precision",
            "micro_recall",
            "micro_f1",
            "weighted_f1",
            "label_wise_accuracy",
            "subset_accuracy",
            "hamming_loss",
            "fmax",
            "per_class",
            "score_scale",
        ]
    print(_t("config_describe_optional") + ", ".join(available))
    while True:
        raw = _read_text(_t("config_select_metrics_enter_comma_separated_metrics_all"))
        selected = [x.strip() for x in raw.split(",") if x.strip()]
        if selected == ["all"]:
            return available
        unknown = [x for x in selected if x not in available]
        if unknown:
            print(_t("config_select_metrics_unknown_metric", p0=f'{unknown}'))
        elif selected:
            return selected


def _custom_component_spec(
    label: str, *, expected: str = "callable", instantiate_class: bool = True
) -> dict[str, Any]:
    while True:
        source = Path(_read_text(_t("config_custom_component_spec_file_path", p0=f'{label}'), parameter_kind="path")).expanduser().resolve()
        if not source.is_file():
            print(_t("config_ask_path_file_does_not_exist", p0=f'{source}'))
            continue
        try:
            symbols = audit_custom_file(source)
        except Exception as exc:
            print(_t("config_custom_component_spec_file_parsing_failed", p0=(_t('terminal_error_label') if get_language() == 'cn' else type(exc).__name__), p1=format_exception(exc)))
            continue
        if not symbols:
            print(_t("config_custom_component_spec_no_top_level_functions_classes_found"))
            continue
        print(_t("config_custom_component_spec_available_symbols"))
        for row in symbols:
            print(
                _t('runtime_experiment_config_2094', p0=row['symbol'], p1=row['kind'], p2=row['line'], p3=row['signature'])
            )
        symbol = _read_text(_t("config_custom_component_spec_select_symbol"))
        raw_kwargs = _read_text(
            _t("config_custom_component_spec_constructor_binding_arguments"),
            default="{}",
            input_hint=_t("config_custom_component_spec_json_object_e_g_dropout_0_1"),
        )
        try:
            kwargs = json.loads(raw_kwargs)
            if not isinstance(kwargs, dict):
                raise ValueError(_t("config_custom_component_spec_kwargs_must_json_object"))
            specification = {"file": str(source), "symbol": symbol, "kwargs": kwargs}
            load_custom(
                specification, expected=expected, instantiate_class=instantiate_class
            )
        except Exception as exc:
            print(_t("config_custom_component_spec_component_import_review_failed", p0=(_t('terminal_error_label') if get_language() == 'cn' else type(exc).__name__), p1=format_exception(exc)))
            continue
        print(_t("config_custom_component_spec_component_review_passed", p0=f'{source.name}', p1=f'{symbol}'))
        return specification


def _configure_custom_components(
    config: MutableMapping[str, Any], model_type: str, on_change=lambda: None
) -> None:
    if model_type == "cnn":
        roles = [
            ("custom_stage", _t("config_configure_custom_components_custom_stage"), "module", True),
            ("custom_downsample", _t("config_configure_custom_components_custom_downsample"), "module", True),
            ("custom_upsample", _t("config_configure_custom_components_custom_upsample"), "module", True),
        ]
        section = config["model"]["cnn"]
    elif model_type == "attention":
        roles = [
            ("custom_layer", _t("config_configure_custom_components_custom_attention_layer"), "module", True),
            ("custom_downsample", _t("config_configure_custom_components_custom_downsample"), "module", True),
        ]
        section = config["model"]["attention"]
    else:
        return
    print(_t("config_configure_custom_components_optional_custom_model_components"))
    print(_t("config_configure_custom_components_select_custom_model_components_python_file"))
    while _yes_no(
        _t("config_configure_custom_components_configure_model_custom_components"),
        False,
        title=_t("config_configure_custom_components_model_custom_components"),
    ):
        selected = _choice(
            _t("config_configure_custom_components_custom_component_attribution"),
            [(key, label) for key, label, _expected, _is_list in roles],
        )
        key, label, expected, is_list = next(row for row in roles if row[0] == selected)
        spec = _custom_component_spec(label, expected=expected)
        if is_list:
            current = list(section.get(key) or [])
            while True:
                raw_index = _read_text(_t("config_configure_custom_components_component_index"), default=str(len(current)))
                try:
                    index = int(raw_index)
                    if index < 0:
                        raise ValueError(_t("config_configure_custom_components_index_cannot_negative"))
                    break
                except ValueError as exc:
                    print(_t("config_parameter_input_error", p0=format_exception(exc)))
            while len(current) <= index:
                current.append(None)
            current[index] = spec
            section[key] = current
        else:
            section[key] = spec
        on_change()


# ==========================
# Reversible new-task workflow
#
# Organize configuration into user-facing stages. Each stage owns related
# parameters, while a small state machine provides backward navigation.
# ==========================
class NewTaskFlow:
    """Build a new task through a reversible in-memory state machine.

    Parameters
    ----------
    manager : ConfigManager
        Project-scoped manager used to create and validate configuration values.

    Notes
    -----
    The flow groups data, model, LandMark, loss, optimizer, runtime, metrics,
    and output settings into coherent stages. Model-specific branches remain
    isolated so parameters from one route cannot leak into another.
    """

    def __init__(self, manager: ConfigManager):
        self.manager = manager
        self.config = manager.initial()
        self.path = manager.temporary_path("new_task")
        self.wizard = Wizard(manager, self.config, self.path)

    # In-memory configuration, step scheduling, and backward navigation.
    def run(self) -> tuple[dict[str, Any], Path]:
        steps = [
            (_t("config_run_1_task_type_output_directory"), self._task_setup),
            (_t("config_run_2_dataset_files"), self._data_paths),
            (_t("config_run_3_data_structure_preprocessing"), self._data),
            (_t("config_run_4_model_type"), self._model_type),
            (_t("config_run_5_model_structure_landmark_configuration"), self._model),
            (_t("config_run_6_loss"), self._loss),
            (_t("config_run_7_optimizer_training_settings"), self._optimizer_training),
            (_t("config_run_8_runtime_environment_resources"), self._runtime),
            (_t("config_run_9_validation_test_evaluation_metrics"), self._evaluation),
            (_t("config_run_10_outputs"), self._output),
        ]
        index = 0
        while index < len(steps):
            title, callback = steps[index]
            print(f"\n=== {title} ===")
            try:
                self._run_section_with_back(callback)
            except BackRequested:
                if index == 0:
                    raise
                index -= 1
                print(_t("config_run_returned", p0=f'{steps[index][0]}'))
            else:
                index += 1
        return self.config, self.wizard.path

    def _run_section_with_back(self, callback: Callable[[], None]) -> None:
        initial = copy.deepcopy(self.config)
        answers: list[str] = []
        original_input = builtins.input
        while True:
            replay = iter(answers)
            captured: list[str] = []

            def read(prompt: str = "") -> str:
                try:
                    return next(replay)
                except StopIteration:
                    raw = original_input(prompt)
                    if raw.strip() != "?" and raw.strip().lower() not in {
                        "b", "back", _t("config_read_text_message"), _t("config_read_text_message_2"),
                    }:
                        captured.append(raw)
                    return raw

            builtins.input = read
            try:
                callback()
                return
            except BackRequested:
                if not answers and not captured:
                    raise
                history = answers + captured
                if not history:
                    raise
                answers = history[:-1]
                self.config.clear()
                self.config.update(copy.deepcopy(initial))
                self.wizard.save()
                print(_t("config_run_section_with_back_returned_previous_input_section"))
            finally:
                builtins.input = original_input

    # Task type, output directory, and dataset inputs form the required prefix.
    def _data_paths(self) -> None:
        self.wizard.ask_path("data.train_path", _t("config_module_training_set_file"), required=True)
        self.wizard.ask_path("data.validation_path", _t("config_module_validation_set_file"), required=True)
        self.wizard.ask_path("data.test_path", _t("config_module_test_set_file"), required=False)
        self.wizard.save("data_paths")

    def _task_setup(self) -> None:
        self._task_type()
        self._output_dir()

    def _output_dir(self) -> None:
        def parse_output(value: str) -> str:
            return str(_resolve_task_output_directory(value))

        self.wizard.ask(
            "paths.output_dir",
            _t("config_module_output_directory"),
            default=self.config["paths"]["output_dir"],
            parser=parse_output,
            input_hint=_t("main_interactive_main_directory_path"),
        )
        self.wizard.save("output_dir")

    def _task_type(self) -> None:
        task_type = self.wizard.choose(
            "task.type",
            _t("config_task_type_select_task_type"),
            [("single_label", _t("config_task_type_single_label")), ("multi_label", _t("config_task_type_multi_label"))],
            self.config["task"].get("type"),
        )
        self.wizard.put("task.type", task_type)
        self.wizard.put("loss.type", "ce" if task_type == "single_label" else "bce")
        self.wizard.put("evaluation.metrics", default_metrics(task_type))
        self.wizard.save("task_type")

    def _data(self) -> None:
        suffixes = [
            Path(self.config["data"][key]).suffix.lower()
            for key in ("train_path", "validation_path", "test_path")
            if self.config["data"].get(key)
        ]
        if any(item in {".csv", ".tsv", ".parquet"} for item in suffixes):
            print(_t("config_data_enter_label_names_as_json_string_list"))
            self.wizard.ask_group(
                _t("config_data_tabular_data_columns"),
                [
                    ("feature_columns", "data.feature_columns"),
                    ("label_columns", "data.label_columns"),
                ],
            )
        if _yes_no(
            _t("config_data_do_data_fields_use_default_mapping_x"),
            True,
            title=_t("config_data_data_field_map_data_field_map"),
        ):
            for key, value in {
                "x": "x",
                "y": "y",
                "mask": "mask",
                "sample_id": "sample_id",
            }.items():
                self.wizard.put(f"data.field_map.{key}", value)
        else:
            self.wizard.ask_group(
                _t("config_data_data_field_mapping"),
                [
                    ("x", "data.field_map.x"),
                    ("y", "data.field_map.y"),
                    ("mask", "data.field_map.mask"),
                    ("sample_id", "data.field_map.sample_id"),
                ],
            )

        while True:
            reports: list[dict[str, Any]] = []
            try:
                pipeline = DataPipeline(self.config)
                for key in ("train_path", "validation_path", "test_path"):
                    value = self.config["data"].get(key)
                    if value:
                        with _progress(_t("config_data_detection", p0=f'{key}', p1=f'{value}')):
                            report = pipeline.inspect(
                                value, full=False, labels_required=True
                            )
                        reports.append(report)
                        print(json.dumps(report, ensure_ascii=False, indent=2))
            except Exception as exc:
                print(_t("config_data_data_detection_failed", p0=(_t('terminal_error_label') if get_language() == 'cn' else type(exc).__name__), p1=format_exception(exc)))
                selected = _choice(
                    _t("config_data_select_what_needs_corrected"),
                    [
                        ("train_path", _t("config_data_re_enter_train_file")),
                        ("validation_path", _t("config_data_re_enter_validation_file")),
                        ("test_path", _t("config_data_re_enter_cancel_test_file")),
                        ("field_map", _t("config_data_reset_field_mappings")),
                    ],
                )
                if selected == "field_map":
                    self.wizard.ask_group(
                        _t("config_data_data_field_mapping"),
                        [
                            ("x", "data.field_map.x"),
                            ("y", "data.field_map.y"),
                            ("mask", "data.field_map.mask"),
                            ("sample_id", "data.field_map.sample_id"),
                        ],
                    )
                else:
                    self.wizard.ask_path(
                        f"data.{selected}",
                        _t("config_data_new", p0=f'{selected}'),
                        required=selected != "test_path",
                    )
                continue
            inconsistencies = validate_cross_split(reports)
            if not inconsistencies:
                break
            print(
                _t("config_data_datasets_have_differences_cannot_resolved_automatically")
                + "\n- ".join(inconsistencies)
            )
            choices = [
                ("train_path", _t("config_data_replace_train_file")),
                ("validation_path", _t("config_data_replace_validation_file")),
            ]
            if self.config["data"].get("test_path"):
                choices.append(("test_path", _t("config_data_replace_remove_test_file")))
            selected = _choice(_t("config_data_user_must_confirm_modify_data_files"), choices)
            self.wizard.ask_path(
                f"data.{selected}",
                _t("config_data_new", p0=f'{selected}'),
                required=selected != "test_path",
            )
        inferred = reports[0]["input_spec"]["input_format"]
        if not self.wizard.confirm(
            "data.input_format", _t("config_data_confirm_all_datasets_use_format", p0=f'{inferred}'), True
        ):
            inferred = self.wizard.choose(
                "data.input_format",
                _t("config_data_manual_lock_format"),
                [(value, value) for value in ("BF", "BLD", "BCHW")],
            )
        self.wizard.put("data.input_format", inferred)
        self.config["data"]["format_source"] = "user_confirmed"
        self.config["data"]["inspection"] = {
            Path(report["path"]).name: report for report in reports
        }
        self.wizard.ask(
            "data.label_names",
            _t("config_data_tag_name_json_list_leave_blank_determined"),
            default=self.config["data"].get("label_names", []),
            parser=parse_value,
            allow_empty=True,
        )
        print(_t("config_data_data_preprocessing"))
        self.wizard.put(
            "data.normalization",
            self.wizard.choose(
                "data.normalization",
                _t("config_module_numeric_normalization"),
                [("none", _t("config_data_no_normalization")), ("zscore", "Z-score"), ("minmax", "Min-Max")],
                self.config["data"].get("normalization", "none"),
            ),
        )
        if any(int(report.get("nonfinite_count_scanned", 0)) > 0 for report in reports):
            self.wizard.put(
                "data.nan_policy",
                self.wizard.choose(
                    "data.nan_policy",
                    _t("config_module_non_finite_value_handling"),
                    [("error", _t("config_data_raise_error_if_nan_inf_found")), ("zero", _t("config_data_replace_nan_inf_0"))],
                    self.config["data"].get("nan_policy", "error"),
                ),
            )
        else:
            self.wizard.put("data.nan_policy", "error")
        self.wizard.save("data")

    # Model-route methods isolate CNN, Attention, and direct LandMark settings.
    def _model_type(self) -> None:
        inferred = self.config["data"]["input_format"]
        while True:
            preselected = getattr(self, 'preselected_model', None)
            self.preselected_model = None
            model_type = preselected or self.wizard.choose(
                "model.type",
                _t("config_model_type_select_model"),
                [
                    ("cnn", "HierarchicalCNNLandMarkClassifier"),
                    ("attention", "HierarchicalAttentionLandMarkClassifier"),
                    ("landmark3d", "LandMarkLayer3D"),
                    ("landmark4d", "LandMarkLayer4D"),
                ],
                self.config["model"].get("type"),
            )
            if model_type == "landmark3d" and inferred != "BLD":
                print(_t("config_model_type_invalid_selection_landmarklayer3d_requires_bld_select_a"))
                continue
            if model_type == "landmark4d" and inferred != "BCHW":
                print(_t("config_model_type_invalid_selection_landmarklayer4d_requires_bchw_select"))
                continue
            self.wizard.put("model.type", model_type)
            if model_type == "attention":
                while True:
                    frontend = self.wizard.choose(
                        "model.attention.frontend",
                        _t("config_model_type_attention_encoding_route"),
                        [("native", _t("config_model_type_native")), ("external_scalar", _t("config_model_type_external_shared_scalar_encoding"))],
                        self.config["model"]["attention"].get("frontend", "native"),
                    )
                    if frontend == "external_scalar" and inferred != "BF":
                        print(_t("config_model_type_invalid_selection_external_scalar_only_accepts_bf"))
                        continue
                    self.wizard.put("model.attention.frontend", frontend)
                    break
                route = (
                    "attention_external_scalar_bf"
                    if frontend == "external_scalar"
                    else f"attention_native_{inferred.lower()}"
                )
            elif model_type == "cnn":
                route = f"cnn_{inferred.lower()}"
            else:
                route = (
                    "landmark_3d_bld"
                    if model_type == "landmark3d"
                    else "landmark_4d_bchw"
                )
            self.wizard.put("model.route_id", route)
            self.wizard.save("model_type")
            return

    def _model(self) -> None:
        model_type = self.config["model"]["type"]
        inferred = self.config["data"]["input_format"]
        if model_type == "cnn":
            self._configure_cnn(inferred)
        elif model_type == "attention":
            self._configure_attention(inferred)
        print(_t("config_model_landmark_configuration"))
        common = self.config["model"]["common"]
        landmark_fields = [("lm_num", "model.common.lm_num")]
        if model_type in {"cnn", "attention"}:
            landmark_fields.append(("lm_dim", "model.common.lm_dim"))
        self.wizard.ask_group(_t("config_model_landmark_dimension_parameters"), landmark_fields)

        default_kernel = (
            "rbf" if inferred == "BF" else ("cosine" if inferred == "BCHW" else "dot")
        )
        aliases = {
            "rbf_like": "rbf",
            "rbf-like": "rbf",
            "euclidean": "l2",
            "cos": "cosine",
            "scaled_dot": "dot",
            "dot_product": "dot",
            "scaled-dot": "dot",
            "polynomial": "poly",
        }
        kernel_choices = [
            ("rbf", _t("config_model_rbf_radial_basis_similarity")),
            ("l2", _t("config_model_l2_euclidean_distance_similarity")),
            ("cosine", _t("config_model_cosine_cosine_similarity")),
            ("dot", _t("config_model_dot_dot_product_similarity")),
            ("poly", _t("config_model_poly_polynomial_kernel")),
        ]
        if model_type in {"landmark3d", "landmark4d"}:
            kernel_choices.append(("custom", _t("config_model_custom_external_custom_kernel")))
        kernel = self.wizard.choose(
            "model.common.kernel",
            "LandMark kernel",
            kernel_choices,
            aliases.get(common.get("kernel"), common.get("kernel")) or default_kernel,
        )
        self.wizard.put("model.common.kernel", kernel)
        if kernel == "custom":
            self.wizard.put(
                "model.direct_landmark.custom_kernel",
                _custom_component_spec(_t("config_model_custom_landmark_kernel"), expected="callable"),
            )

        activation = self.wizard.choose(
            "model.common.activation",
            "LandMark activation",
            [
                (value, value)
                for value in ("identity", "sigmoid", "softmax", "topk", "topk_softmax")
            ]
            + [("custom", _t("config_model_custom_external_custom_activation"))],
            common.get("activation", "softmax"),
        )
        self.wizard.put("model.common.activation", activation)
        custom_activation_path = (
            "model.cnn.custom_activation"
            if model_type == "cnn"
            else "model.attention.custom_activation"
            if model_type == "attention"
            else "model.direct_landmark.custom_activation"
        )
        if activation == "custom":
            self.wizard.put(
                custom_activation_path,
                _custom_component_spec(
                    _t("config_model_custom_landmark_activation"), expected="callable"
                ),
            )
        else:
            self.wizard.put(custom_activation_path, None)
        self.wizard.put(
            "model.common.activation_dim",
            self.wizard.choose(
                "model.common.activation_dim",
                _t("config_model_activation_dimension"),
                [("LM", _t("config_model_lm_landmark_dimension")), ("L", _t("config_model_l_sequence_spatial_position_dimension"))],
                common.get("activation_dim", "LM"),
            ),
        )
        self.wizard.put(
            "model.common.pool",
            self.wizard.choose(
                "model.common.pool",
                "LandMark pool",
                [(v, v) for v in ("mean", "sum", "max")],
                common.get("pool", "mean"),
            ),
        )
        if activation in {"topk", "topk_softmax"}:
            lm_num = int(self.config["model"]["common"]["lm_num"])
            self.wizard.ask(
                "model.common.top_k",
                "topK",
                default=common.get("top_k") or min(8, lm_num),
                parser=int,
                validator=lambda value: (_ for _ in ()).throw(
                    ConfigError(_t("config_model_topk_cannot_exceed_lmnum", p0=f'{lm_num}'))
                )
                if value > lm_num
                else None,
            )
        else:
            self.wizard.put("model.common.top_k", None)
        self.wizard.ask(
            "model.common.dropout",
            "LandMark dropout",
            default=common.get("dropout", 0.0),
            parser=float,
        )
        weight_mode_default = (
            "off"
            if not common.get("use_w", True)
            else "per_feature"
            if common.get("w_per_feature", True)
            else "per_landmark"
        )
        weight_mode = _choice(
            _t("config_model_select_landmark_feature_weighting_method"),
            [
                ("off", _t("config_model_do_not_use_learnable_weight_w")),
                ("per_landmark", _t("config_model_one_w_per_landmark_shared_across_features")),
                ("per_feature", _t("config_model_use_one_w_each_feature_each_landmark")),
            ],
            weight_mode_default,
            help_title=_t("config_model_parameter_help_landmark_feature_weighting"),
            help_text=(
                _t("config_model_w_participates_similarity_calculation_between_landmarks")
            ),
            title=_t("config_model_landmark_feature_weights_landmark_feature_weights"),
        )
        use_w = weight_mode != "off"
        self.wizard.put("model.common.use_w", use_w)
        self.wizard.put("model.common.w_per_feature", weight_mode == "per_feature")

        if model_type in {"cnn", "attention"}:
            self._configure_landmark_readout(model_type)
        else:
            direct_fields = [
                ("kernel_parameters", "model.direct_landmark.kernel_parameters")
            ]
            if use_w:
                direct_fields.append(("w_init", "model.direct_landmark.w_init"))
            direct_fields.append(("eps", "model.direct_landmark.eps"))
            self.wizard.ask_group(_t("config_model_direct_landmark_parameters"), direct_fields)

        self._configure_landmark_diversity()
        self.wizard.save("model")
        _configure_custom_components(self.config, model_type, self.wizard.save)
        self.wizard.save()

    def _configure_cnn(self, input_format: str) -> None:
        cfg = self.config["model"]["cnn"]
        print(_t("config_configure_cnn_cnn_hierarchy"))
        def validate_cnn_structure(values: Mapping[str, Any]) -> None:
            depth = len(values["channels"])
            for key in ("kernel_sizes", "strides"):
                if len(values[key]) != depth:
                    raise ConfigError(
                        _t("config_validate_cnn_structure_must_contain_items_received", p0=f'{key}', p1=f'{depth}', p2=f'{len(values[key])}')
                    )

        structure = self.wizard.ask_group(
            _t("config_configure_cnn_cnn_hierarchy_parameters"),
            [
                ("channels", "model.cnn.channels"),
                ("kernel_sizes", "model.cnn.kernel_sizes"),
                ("strides", "model.cnn.strides"),
            ],
            validator=validate_cnn_structure,
        )
        depth = len(structure["channels"])
        print(_t("config_configure_cnn_cnn_depth_stage_count_now", p0=f'{depth}'))
        self.wizard.put(
            "model.cnn.norm",
            self.wizard.choose(
                "model.cnn.norm",
                _t("config_configure_cnn_cnn_normalization"),
                [("none", _t("config_configure_cnn_do_not_use")), ("batch", "BatchNorm")],
                cfg.get("norm", "none"),
            ),
        )
        if input_format == "BF":
            lift = self.wizard.choose(
                "model.cnn.lift_type",
                _t("config_configure_cnn_bf_lifting_method"),
                [
                    ("monotonic", "monotonic"),
                    ("linear_reshape", "linear_reshape"),
                    ("custom", _t("config_configure_cnn_custom_external_custom_lift")),
                ],
                cfg.get("lift_type", "monotonic"),
            )
            self.wizard.put("model.cnn.lift_type", lift)
            self.wizard.ask(
                "model.cnn.lift_dim",
                _t("config_configure_cnn_lifting_dimension"),
                default=cfg.get("lift_dim"),
                parser=parse_value,
                allow_empty=True,
            )
            if lift == "custom":
                self.wizard.put(
                    "model.cnn.custom_lift",
                    _custom_component_spec(_t("config_configure_cnn_custom_cnn_lift"), expected="module"),
                )
        pos = self.wizard.choose(
            "model.cnn.positional_encoding",
            _t("config_configure_cnn_cnn_positional_encoding"),
            [(v, v) for v in ("none", "sinusoidal", "learnable")]
            + [("custom", _t("config_configure_cnn_custom_external_custom_location_coding"))],
            cfg.get("positional_encoding", "none"),
        )
        self.wizard.put("model.cnn.positional_encoding", pos)
        if pos != "none":
            self.wizard.ask(
                "model.cnn.pos_max_len",
                _t("config_configure_cnn_maximum_positional_encoding_length"),
                default=cfg.get("pos_max_len"),
                parser=parse_value,
                allow_empty=True,
            )
        if pos == "custom":
            self.wizard.put(
                "model.cnn.custom_positional_encoding",
                _custom_component_spec(_t("config_configure_cnn_custom_cnn_positional_encoding"), expected="module"),
            )
    def _configure_attention(self, input_format: str) -> None:
        cfg = self.config["model"]["attention"]
        def validate_attention(values: Mapping[str, Any]) -> None:
            if values["dim_model"] % values["num_heads"] != 0:
                raise ConfigError(
                    _t("config_validate_attention_dim_model_must_divisible_by_num_heads", p0=f"{values['dim_model']}", p1=f"{values['num_heads']}")
                )

        self.wizard.ask_group(
            _t("config_configure_attention_attention_main_parameters"),
            [
                ("dim_model", "model.attention.dim_model"),
                ("num_layers", "model.attention.num_layers"),
                ("num_heads", "model.attention.num_heads"),
                ("ff_dim", "model.attention.ff_dim"),
                ("use_all_layers", "model.attention.use_all_layers"),
                ("norm_first", "model.attention.norm_first"),
            ],
            validator=validate_attention,
        )
        if cfg.get("frontend") == "external_scalar":
            ext = cfg["external_scalar"]
            self.wizard.put(
                "model.attention.external_scalar.encoder_type",
                self.wizard.choose(
                    "model.attention.external_scalar.encoder_type",
                    _t("config_configure_attention_scalar_encoder"),
                    [
                        (v, v)
                        for v in (
                            "shared_linear",
                            "shared_res_mlp",
                            "shared_piecewise",
                            "shared_basis",
                            "shared_rbf",
                        )
                    ],
                    ext.get("encoder_type", "shared_rbf"),
                ),
            )
            self.wizard.ask_group(
                _t("config_configure_attention_external_shared_scalar_encoding_settings"),
                [
                    ("output_dim", "model.attention.external_scalar.output_dim"),
                    ("hidden_dim", "model.attention.external_scalar.hidden_dim"),
                    ("num_basis", "model.attention.external_scalar.num_basis"),
                    ("value_min", "model.attention.external_scalar.value_min"),
                    ("value_max", "model.attention.external_scalar.value_max"),
                    (
                        "clip_quantile",
                        "model.attention.external_scalar.clip_quantile",
                    ),
                ],
            )
        elif input_format == "BF":
            lift = self.wizard.choose(
                "model.attention.lift_type",
                _t("config_configure_cnn_bf_lifting_method"),
                [
                    ("monotonic", "monotonic"),
                    ("linear_reshape", "linear_reshape"),
                    ("custom", _t("config_configure_cnn_custom_external_custom_lift")),
                ],
                cfg.get("lift_type", "monotonic"),
            )
            self.wizard.put("model.attention.lift_type", lift)
            self.wizard.ask(
                "model.attention.lift_dim",
                _t("config_configure_cnn_lifting_dimension"),
                default=cfg.get("lift_dim"),
                parser=parse_value,
                allow_empty=True,
            )
            if lift == "custom":
                self.wizard.put(
                    "model.attention.custom_lift",
                    _custom_component_spec(_t("config_configure_attention_custom_attention_lift"), expected="module"),
                )
        elif input_format == "BCHW":
            self.wizard.ask_group(
                _t("config_configure_attention_attention_image_patch_settings"),
                [
                    ("patch_size", "model.attention.patch_size"),
                    ("patch_stride", "model.attention.patch_stride"),
                    ("patch_padding", "model.attention.patch_padding"),
                    ("patch_dilation", "model.attention.patch_dilation"),
                ],
            )
        pos = self.wizard.choose(
            "model.attention.positional_encoding",
            _t("config_configure_attention_attention_positional_encoding"),
            [(v, v) for v in ("none", "sinusoidal", "learnable")]
            + [("custom", _t("config_configure_cnn_custom_external_custom_location_coding"))],
            cfg.get("positional_encoding", "sinusoidal"),
        )
        self.wizard.put("model.attention.positional_encoding", pos)
        if pos != "none":
            self.wizard.ask(
                "model.attention.pos_max_len",
                _t("config_configure_cnn_maximum_positional_encoding_length"),
                default=cfg.get("pos_max_len"),
                parser=parse_value,
                allow_empty=True,
            )
        if pos == "custom":
            self.wizard.put(
                "model.attention.custom_positional_encoding",
                _custom_component_spec(_t("config_configure_attention_custom_attention_positional_encoding"), expected="module"),
            )
    def _configure_landmark_readout(self, model_type: str) -> None:
        cfg = self.config["model"][model_type]
        prefix = f"model.{model_type}"
        scope = _t("config_configure_landmark_readout_scales") if model_type == "cnn" else _t("config_configure_landmark_readout_levels")
        title = "CNN" if model_type == "cnn" else "Attention"
        self.wizard.put(
            f"{prefix}.share_landmark_head",
            self.wizard.confirm(
                f"{prefix}.share_landmark_head",
                _t("config_configure_landmark_readout_shares_landmark_head", p0=f'{scope}'),
                bool(cfg.get("share_landmark_head", True)),
            ),
        )
        readout = self.wizard.choose(
            f"{prefix}.readout",
            f"{title} readout",
            [("pool", "pool"), ("reassign", "reassign")],
            cfg.get("readout", "reassign" if model_type == "cnn" else "pool"),
        )
        self.wizard.put(f"{prefix}.readout", readout)
        if readout == "reassign":
            self.wizard.put(
                f"{prefix}.evidence_reduce",
                self.wizard.choose(
                    f"{prefix}.evidence_reduce",
                    _t("config_configure_landmark_readout_evidence_aggregation"),
                    [(v, v) for v in ("mean", "sum", "max")],
                    cfg.get("evidence_reduce", "mean"),
                ),
            )
            self.wizard.put(
                f"{prefix}.scale_balanced",
                self.wizard.confirm(
                    f"{prefix}.scale_balanced",
                    _t("config_configure_landmark_readout_enable_scale_balancing"),
                    bool(cfg.get("scale_balanced", True)),
                ),
            )

    def _configure_landmark_diversity(self) -> None:
        enabled = self.wizard.confirm(
            "loss.landmark_diversity.enabled",
            _t("config_configure_landmark_diversity_enable_landmark_diversity_regularization"),
            bool(self.config["loss"]["landmark_diversity"].get("enabled")),
        )
        self.wizard.put("loss.landmark_diversity.enabled", enabled)
        if enabled:
            self.wizard.ask_group(
                _t("config_configure_landmark_diversity_landmark_diversity_settings"),
                [
                    ("weight", "loss.landmark_diversity.weight"),
                    ("margin", "loss.landmark_diversity.margin"),
                    ("absolute", "loss.landmark_diversity.absolute"),
                ],
            )

    # Training objective, optimizer, resources, evaluation, and output stages.
    def _loss(self) -> None:
        task_type = self.config["task"]["type"]
        choices = (
            [
                ("ce", "CrossEntropyLoss"),
                ("weighted_ce", _t("config_loss_crossentropyloss_category_weight")),
                ("custom", _t("config_loss_custom_loss")),
            ]
            if task_type == "single_label"
            else [
                ("bce", "BCEWithLogitsLoss"),
                ("weighted_bce", _t("label_weighted_bce")),
                ("asl", _t("label_asl")),
                ("custom", _t("config_loss_custom_loss")),
            ]
        )
        self.wizard.put(
            "loss.type",
            self.wizard.choose(
                "loss.type", "Loss", choices, self.config["loss"].get("type")
            ),
        )
        loss_type = self.config["loss"]["type"]
        if loss_type == "weighted_ce":
            current_mode = self.config["loss"]["class_weight"].get("mode")
            if current_mode not in {"auto", "manual"}:
                current_mode = "auto"
            mode = self.wizard.choose(
                "loss.class_weight.mode",
                _t("config_loss_class_weight_source"),
                [("auto", _t("config_loss_compute_automatically_train_only")), ("manual", _t("config_loss_manual_input"))],
                current_mode,
            )
            self.wizard.put("loss.class_weight.mode", mode)
            if mode == "manual":
                self.wizard.ask(
                    "loss.class_weight.values",
                    _t("config_loss_class_weights"),
                    default=self.config["loss"]["class_weight"].get("values"),
                    parser=parse_value,
                    input_hint=_t("config_loss_json_numeric_list_model_output_order"),
                )
        elif loss_type == "weighted_bce":
            current_mode = self.config["loss"]["pos_weight"].get("mode")
            if current_mode not in {"auto", "manual"}:
                current_mode = "auto"
            mode = self.wizard.choose(
                "loss.pos_weight.mode",
                _t("config_loss_pos_weight_source"),
                [("auto", _t("config_loss_compute_automatically_train_only")), ("manual", _t("config_loss_manual_input"))],
                current_mode,
            )
            self.wizard.put("loss.pos_weight.mode", mode)
            if mode == "manual":
                self.wizard.ask(
                    "loss.pos_weight.values",
                    "pos_weight",
                    default=self.config["loss"]["pos_weight"].get("values"),
                    parser=parse_value,
                    input_hint=_t("config_loss_json_numeric_list_model_output_order"),
                )
        elif loss_type == "asl":
            self.wizard.ask_group(
                _t("config_loss_asl_parameters"),
                [
                    ("gamma_pos", "loss.asl.gamma_pos"),
                    ("gamma_neg", "loss.asl.gamma_neg"),
                    ("clip", "loss.asl.clip"),
                    ("eps", "loss.asl.eps"),
                    ("reduction", "loss.asl.reduction"),
                    (
                        "disable_torch_grad_focal_loss",
                        "loss.asl.disable_torch_grad_focal_loss",
                    ),
                ],
            )
        elif loss_type == "custom":
            self.wizard.put(
                "loss.custom", _custom_component_spec(_t("config_loss_custom_loss"), expected="module")
            )
        self.wizard.save("loss")

    def _optimizer_training(self) -> None:
        self.wizard.put(
            "optimizer.type",
            self.wizard.choose(
                "optimizer.type",
                "Optimizer",
                [
                    (value, value)
                    for value in (
                        "AdamW",
                        "Adam",
                        "SGD",
                        "RMSprop",
                        "Adagrad",
                        "custom",
                    )
                ],
                self.config["optimizer"].get("type", "AdamW"),
            ),
        )
        if self.config["optimizer"]["type"] == "custom":
            self.wizard.put(
                "optimizer.custom",
                _custom_component_spec(_t("config_optimizer_training_custom_optimizer"), instantiate_class=False),
            )
        optimizer_type = self.config["optimizer"]["type"]
        optimizer_fields = [
            ("lr", "optimizer.lr"),
            ("weight_decay", "optimizer.weight_decay"),
        ]
        if optimizer_type in {"Adam", "AdamW"}:
            optimizer_fields.extend(
                [
                    ("betas", "optimizer.betas"),
                    ("eps", "optimizer.eps"),
                    ("amsgrad", "optimizer.amsgrad"),
                ]
            )
        elif optimizer_type in {"SGD", "RMSprop"}:
            optimizer_fields.append(("momentum", "optimizer.momentum"))
            if optimizer_type == "RMSprop":
                optimizer_fields.append(("eps", "optimizer.eps"))
        elif optimizer_type == "Adagrad":
            optimizer_fields.append(("eps", "optimizer.eps"))
        optimizer_fields.extend(
            [
                (
                    "exclude_bias_norm_from_weight_decay",
                    "optimizer.exclude_bias_norm_from_weight_decay",
                ),
                ("parameter_groups", "optimizer.parameter_groups"),
            ]
        )

        def validate_optimizer(values: Mapping[str, Any]) -> None:
            for index, group in enumerate(values["parameter_groups"]):
                if not isinstance(group, Mapping) or not group.get("prefixes"):
                    raise ConfigError(
                        _t("config_validate_optimizer_parameter_groups_must_provide_non_empty_prefixes", p0=f'{index}')
                    )

        self.wizard.ask_group(
            _t("config_optimizer_training_parameters", p0=f'{optimizer_type}'),
            optimizer_fields,
            validator=validate_optimizer,
        )
        print(_t("config_optimizer_training_learning_rate_scheduler"))
        print(_t("config_optimizer_training_adjust_learning_rate_by_epoch_validation_metric"))
        self.wizard.put(
            "scheduler.type",
            self.wizard.choose(
                "scheduler.type",
                "Scheduler",
                [
                    ("none", _t("config_optimizer_training_none_does_not_automatically_adjust_learning_rate")),
                    ("StepLR", _t("config_optimizer_training_steplr_multiply_learning_rate_at_fixed_epoch")),
                    ("MultiStepLR", _t("config_optimizer_training_multisteplr_multiply_learning_rate_at_specified_epochs")),
                    (
                        "CosineAnnealingLR",
                        _t("config_optimizer_training_cosineannealinglr_decay_learning_rate_along_cosine_curv"),
                    ),
                    (
                        "ReduceLROnPlateau",
                        _t("config_optimizer_training_reducelronplateau_reduce_learning_rate_when_validation"),
                    ),
                    ("ExponentialLR", _t("config_optimizer_training_exponentiallr_multiply_learning_rate_by_fixed_factor")),
                    ("custom", _t("config_optimizer_training_custom_load_custom_scheduler_external_python_file")),
                ],
                self.config["scheduler"].get("type", "none"),
            ),
        )
        if self.config["scheduler"]["type"] == "custom":
            self.wizard.put(
                "scheduler.custom",
                _custom_component_spec(_t("config_optimizer_training_custom_scheduler"), instantiate_class=False),
            )
        scheduler_type = self.config["scheduler"]["type"]
        scheduler_fields: list[tuple[str, str]] = []
        if scheduler_type == "StepLR":
            scheduler_fields = [
                ("step_size", "scheduler.step_size"),
                ("gamma", "scheduler.gamma"),
            ]
        elif scheduler_type == "MultiStepLR":
            if not self.config["scheduler"].get("milestones"):
                self.wizard.put("scheduler.milestones", [30, 60])
            scheduler_fields = [
                ("milestones", "scheduler.milestones"),
                ("gamma", "scheduler.gamma"),
            ]
        elif scheduler_type == "CosineAnnealingLR":
            scheduler_fields = [
                ("t_max", "scheduler.t_max"),
                ("eta_min", "scheduler.eta_min"),
            ]
        elif scheduler_type == "ReduceLROnPlateau":
            scheduler_fields = [
                ("factor", "scheduler.factor"),
                ("patience", "scheduler.patience"),
            ]
        elif scheduler_type == "ExponentialLR":
            scheduler_fields = [("gamma", "scheduler.gamma")]
        if scheduler_fields:
            self.wizard.ask_group(_t("config_optimizer_training_parameters", p0=f'{scheduler_type}'), scheduler_fields)
        if scheduler_type == "ReduceLROnPlateau":
            monitors = [
                "validation.loss",
                *[
                    f"validation.{name}"
                    for name in default_metrics(self.config["task"]["type"])
                ],
            ]
            self.wizard.put(
                "scheduler.monitor",
                self.wizard.choose(
                    "scheduler.monitor",
                    _t("config_optimizer_training_monitored_validation_metric"),
                    [(value, value) for value in monitors],
                    self.config["scheduler"].get("monitor", "validation.loss"),
                ),
            )
        if self.config["training"].get("epochs") is None:
            self.wizard.put("training.epochs", 500)
        if not self.config["training"]["early_stopping"].get("enabled", True):
            self.wizard.put("training.early_stopping.patience", 0)
        training_values = self.wizard.ask_group(
            _t("config_optimizer_training_core_training_settings_early_stop_patience_0"),
            [
                ("epochs", "training.epochs"),
                ("seed", "training.seed"),
                ("early_stop_patience", "training.early_stopping.patience"),
                ("gradient_clip_norm", "training.gradient_clip_norm"),
            ],
        )
        self.wizard.put(
            "training.early_stopping.enabled",
            training_values["early_stop_patience"] > 0,
        )
        available = ["loss", *default_metrics(self.config["task"]["type"])]
        previous = self.config["training"]["checkpoint_selection"].get("rules") or []
        default_primary = previous[0].get("metric", "loss") if previous else "loss"
        if default_primary not in available:
            default_primary = "loss"
        default_secondary = previous[1].get("metric") if len(previous) > 1 else None
        print(_t("config_optimizer_training_available_validation_metrics") + _t("ui_list_separator").join(available))
        while True:
            try:
                raw = _read_text(
                    _t("config_optimizer_training_best_model_selection_primary_optional_secondary_metric"),
                    default=_render_parameter_group(
                        {"primary": default_primary, "secondary": default_secondary}
                    ),
                    input_hint=_t("config_optimizer_training_primary_loss_secondary_none_primary_required_metric"),
                    help_title=_t("config_optimizer_training_best_model_selection_rules"),
                    help_text=(
                        _t("config_optimizer_training_primary_metric_required_secondary_metric_may_none") + _t("ui_list_separator").join(available)
                    ),
                )
                selection = _parse_parameter_group(raw)
                unknown = set(selection) - {"primary", "secondary"}
                if unknown:
                    raise ConfigError(_t("config_optimizer_training_unknown_selection", p0=f"{', '.join(sorted(unknown))}"))
                best_by = selection.get("primary")
                second = selection.get("secondary")
                if best_by not in available:
                    raise ConfigError(_t("config_optimizer_training_primary_must_selected_optional_validation_metrics_above"))
                if second is not None and (second not in available or second == best_by):
                    raise ConfigError(_t("config_optimizer_training_secondary_must_none_optional_metric_different_primary"))
                break
            except (ConfigError, ValueError) as exc:
                print(_t("config_parameter_input_error", p0=format_exception(exc)))
        rules = [
            {
                "metric": best_by,
                "mode": "min" if best_by == "loss" else "max",
                "tolerance": 0.0,
            }
        ]
        if second is not None:
            rules.append(
                {
                    "metric": second,
                    "mode": "min" if second == "loss" else "max",
                    "tolerance": 0.0,
                }
            )
        self.wizard.put("training.checkpoint_selection.rules", rules)
        self.wizard.save("training")

    def _runtime(self) -> None:
        self.wizard.ask(
            "runtime.device",
            "device",
            default=self.config["runtime"].get("device", "auto"),
            parser=lambda value: value.strip(),
        )
        batch_settings = self.wizard.ask_group(
            _t("config_runtime_training_batch_settings"),
            [
                ("physical_batch_size", "training.physical_batch_size"),
                (
                    "gradient_accumulation_steps",
                    "training.gradient_accumulation_steps",
                ),
            ],
        )
        self.wizard.put(
            "training.evaluation_batch_size",
            batch_settings["physical_batch_size"],
        )
        loader_settings = self.wizard.ask_group(
            _t("config_runtime_dataloader_base_settings"),
            [
                ("num_workers", "runtime.num_workers"),
                ("pin_memory", "runtime.pin_memory"),
            ],
        )
        if loader_settings["num_workers"] > 0:
            self.wizard.ask_group(
                _t("config_runtime_dataloader_multiprocessing_settings"),
                [
                    ("persistent_workers", "runtime.persistent_workers"),
                    ("prefetch_factor", "runtime.prefetch_factor"),
                ],
            )
        else:
            self.wizard.put("runtime.persistent_workers", False)
        self.wizard.put(
            "runtime.precision",
            self.wizard.choose(
                "runtime.precision",
                _t("config_runtime_precision"),
                [
                    ("amp_fp16", _t("config_runtime_fp16_amp_automatic_fallback_failure")),
                    ("tf32", _t("config_runtime_tf32_falling_back_fp32_failure")),
                    ("fp32", "FP32"),
                ],
                self.config["runtime"].get("precision", "amp_fp16"),
            ),
        )
        compile_mode = self.config["runtime"]["compile"].get("mode", "auto")
        if compile_mode != "off":
            compile_mode = "auto"
        self.wizard.put(
            "runtime.compile.mode",
            self.wizard.choose(
                "runtime.compile.mode",
                "torch.compile",
                [("auto", _t("config_runtime_enable")), ("off", _t("config_runtime_close"))],
                compile_mode,
            ),
        )
        if self.config["runtime"]["compile"]["mode"] != "off":
            self.wizard.ask_group(
                _t("config_runtime_torch_compile_settings"),
                [
                    ("backend", "runtime.compile.backend"),
                    ("compile_mode", "runtime.compile.compile_mode"),
                    ("fullgraph", "runtime.compile.fullgraph"),
                    ("dynamic", "runtime.compile.dynamic"),
                ],
            )
        if os.name == "posix" and Path("/dev/shm").is_dir():
            enabled = self.wizard.confirm(
                "runtime.linux_cache.enabled",
                _t("config_runtime_use_temporary_cache_linux_dev_shm"),
                bool(self.config["runtime"]["linux_cache"].get("enabled")),
            )
            self.wizard.put("runtime.linux_cache.enabled", enabled)
            if enabled:
                self.wizard.ask_group(
                    _t("config_runtime_linux_cache_settings"),
                    [
                        (
                            "flush_every_model_saves",
                            "runtime.linux_cache.flush_every_model_saves",
                        ),
                        ("min_free_ratio", "runtime.linux_cache.min_free_ratio"),
                        ("min_free_gb", "runtime.linux_cache.min_free_gb"),
                    ],
                )
        self.wizard.save("runtime")

    def _evaluation(self) -> None:
        task_type = self.config["task"]["type"]
        self.wizard.put("evaluation.metrics", _select_metrics(task_type))
        enabled = set(self.config["evaluation"]["metrics"])
        for rule in self.config["training"]["checkpoint_selection"]["rules"]:
            if rule["metric"] != "loss":
                enabled.add(rule["metric"])
        self.wizard.put("evaluation.metrics", sorted(enabled))
        if task_type == "multi_label":
            mode = self.wizard.choose(
                "evaluation.threshold.mode",
                _t("config_evaluation_threshold_rule"),
                [
                    ("fixed", _t("config_evaluation_fixed_global_threshold")),
                    ("validation_global", _t("config_evaluation_validation_only_global_calibration")),
                ],
                self.config["evaluation"]["threshold"].get("mode", "fixed"),
            )
            self.wizard.put("evaluation.threshold.mode", mode)
            if mode == "fixed":
                self.wizard.ask(
                    "evaluation.threshold.value",
                    "threshold",
                    default=self.config["evaluation"]["threshold"].get("value", 0.5),
                    parser=float,
                )
            else:
                def validate_threshold_grid(values: Mapping[str, Any]) -> None:
                    start = float(values["grid_start"])
                    end = float(values["grid_end"])
                    step = float(values["grid_step"])
                    if not 0.0 <= start < end <= 1.0:
                        raise ConfigError(
                            _t("config_validate_threshold_grid_threshold_search_range_must_satisfy_0_grid")
                        )
                    if step <= 0 or step > end - start:
                        raise ConfigError(_t("config_validate_threshold_grid_grid_step_must_positive_cannot_greater_than"))

                self.wizard.ask_group(
                    _t("config_evaluation_validation_threshold_search_settings"),
                    [
                        ("grid_start", "evaluation.threshold.grid_start"),
                        ("grid_end", "evaluation.threshold.grid_end"),
                        ("grid_step", "evaluation.threshold.grid_step"),
                    ],
                    validator=validate_threshold_grid,
                )
                if "fmax" not in self.config["evaluation"]["metrics"]:
                    self.config["evaluation"]["metrics"].append("fmax")
                    self.wizard.save()
        if self.config["scheduler"].get("type") == "ReduceLROnPlateau":
            monitor = str(self.config["scheduler"].get("monitor", "validation.loss"))
            metric = monitor.removeprefix("validation.")
            if metric != "loss" and metric not in self.config["evaluation"]["metrics"]:
                self.config["evaluation"]["metrics"].append(metric)
                self.wizard.save()
        self.wizard.save("evaluation")

    def _output(self) -> None:
        save_process = self.wizard.confirm(
            "output.save_process_checkpoints",
            _t("config_output_save_additional_intermediate_checkpoints"),
            bool(self.config["output"].get("save_process_checkpoints")),
        )
        self.wizard.put("output.save_process_checkpoints", save_process)
        if save_process:
            self.wizard.ask_group(
                _t("config_output_process_checkpoint_parameters"),
                [
                    ("checkpoint_interval", "output.checkpoint_interval"),
                    ("checkpoint_epochs", "output.checkpoint_epochs"),
                    (
                        "keep_last_process_checkpoints",
                        "output.keep_last_process_checkpoints",
                    ),
                ],
            )
        self.wizard.save("output")


def new_config_wizard(manager: ConfigManager, model_type: str | None = None) -> tuple[dict[str, Any], Path]:
    flow = NewTaskFlow(manager)
    flow.preselected_model = model_type
    return flow.run()


# ==========================
# Help topics and parameter guidance
#
# Present concise workflow guidance, interactive command references, and the
# searchable FieldSpec catalog without duplicating validation definitions.
# ==========================
HELP_TOPICS = {'choose': 'config_module_new_training_task_configure_data_model_training',
    'first_run': 'config_module_1_select_task_type_output_directory_2',
    'data_model': 'config_module_data_formats_bf_tabular_features_bld_sequence',
    'commands': 'config_module_general_interactive_commands_q_at_main_menu',
    'cli': 'config_show_help_how_do_i_run_command_line'}


def _print_help_section(topic: str) -> None:
    from common.configuration import show_commands, configuration_help
    if topic == 'cli':
        show_commands('train', get_language(), interactive=True)
    elif topic == 'config':
        configuration_help('train', get_language())
    else:
        key = HELP_TOPICS.get(topic)
        if key is None:
            raise ConfigError(topic)
        _print_help_panel(_t('main_interactive_main_help'), _t(key))


def _help_parameter_catalog(manager: ConfigManager, *, model: bool | None = None) -> None:
    groups = ('model',) if model else ('task', 'paths', 'data', 'loss', 'optimizer', 'scheduler', 'training', 'runtime', 'evaluation', 'output', 'visualization')
    if model is None:
        try:
            labels = {
                'model': 'help_group_model', 'task': 'runtime_help_group_task',
                'paths': 'runtime_help_group_paths', 'data': 'help_group_data',
                'loss': 'help_group_loss', 'optimizer': 'help_group_optimizer',
                'scheduler': 'help_group_scheduler', 'training': 'help_group_training',
                'runtime': 'help_group_runtime', 'evaluation': 'help_group_evaluation',
                'output': 'runtime_help_group_output', 'visualization': 'help_group_visualization',
            }
            group = _choice(_t('config_show_help_browse_parameters_by_category'),
                            [(name, _t(labels[name]) if get_language() == 'cn' else name)
                             for name in ('model', *groups)])
        except BackRequested:
            return
        groups = (group,)
    for group in groups:
        _print_settable_keys(manager, manager.initial(), group + '.')


def _help_parameter_query(manager: ConfigManager) -> None:
    from common.cli_help import indent_help_text
    try:
        query = _read_text(_t("config_help_parameter_query_enter_full_parameter_path_search_keyword"))
    except BackRequested:
        return
    if query in manager.list_settable():
        _print_parameter_help(manager, query, manager.initial())
        return
    matches = manager.find(query)
    if not matches:
        print(_t("config_help_parameter_query_no_parameters_found", p0=f'{query}'))
        return
    print(_t("config_help_parameter_query_found_matching_parameters", p0=f'{len(matches)}'))
    for key in matches:
        print(f"- {key}")
        print(indent_help_text(_field_description(key)))
    print(_t("config_help_parameter_query_open_describe_one_parameter_again_enter_its"))


def show_help(manager: ConfigManager, topic: str | None = None) -> None:
    from common.configuration import show_workflow_help
    from train import build_parser
    if topic:
        if topic == 'parameters':
            _help_parameter_catalog(manager)
        else:
            _print_help_section(topic)
        return
    show_workflow_help('train', build_parser())


# ==========================
# Pre-execution inspection and output confirmation
#
# Inspect standalone datasets and require an explicit decision before an
# existing task directory can be cleared or replaced.
# ==========================
def inspect_data_tool(
    manager: ConfigManager, entry_script: str | os.PathLike[str]
) -> None:
    config = manager.initial()
    path = _read_existing_file(_t("config_inspect_data_tool_data_file_path"), required=True)
    assert path is not None
    declared = _choice(
        _t("config_inspect_data_tool_declared_input_format"),
        [("auto", _t("config_inspect_data_tool_auto_detect")), ("BF", "BF"), ("BLD", "BLD"), ("BCHW", "BCHW")],
        "auto",
    )
    config["data"]["input_format"] = None if declared == "auto" else declared
    full = _yes_no(_t("config_inspect_data_tool_perform_full_scan"), False)
    arguments = ["--inspect-data", str(path), "--inspect-format", declared]
    if full:
        arguments.append("--full-scan")
    _print_cli_command(_format_cli_command(entry_script, [*arguments, "--yes"]))
    with _progress(_t("config_inspect_data_tool_inspect_dataset", p0=f'{path.name}')):
        report = DataPipeline(config).inspect(path, full=full)
    print(json.dumps(report, ensure_ascii=False, indent=2))



def _confirm_output(
    config: MutableMapping[str, Any],
    *,
    assume_yes: bool,
    config_path: Path | None = None,
) -> bool:
    return assume_yes or _yes_no(_t("config_confirm_output_start"), True)

# ==========================
# Config-file and command-line construction
#
# Load existing JSON, merge validated ``--set`` or ``--set-file`` overrides,
# derive safe CLI defaults, and validate in memory before execution.
# ==========================
def _collect_cli_overrides(
    overrides: Sequence[str], set_file: Path | None
) -> list[str]:
    collected: list[str] = []
    if set_file is not None:
        if not set_file.is_file():
            raise ConfigError(_t("config_collect_cli_overrides_key_value_override_file_does_not_exist", p0=f'{set_file}'))
        for raw in set_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line and not line.startswith("#"):
                collected.append(line)
    collected.extend(overrides)
    return collected


def _apply_new_task_cli_defaults(
    manager: ConfigManager,
    config: dict[str, Any],
    changed_paths: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_type = config.get("task", {}).get("type")
    derived: list[str] = []
    if task_type in {"single_label", "multi_label"}:
        if "loss.type" not in changed_paths:
            derived.append(
                f"loss.type={'ce' if task_type == 'single_label' else 'bce'}"
            )
        if "evaluation.metrics" not in changed_paths:
            metrics = json.dumps(default_metrics(task_type), ensure_ascii=False)
            derived.append(f"evaluation.metrics={metrics}")
    if not derived:
        return config, []
    candidate, changes = manager.apply_overrides(config, derived)
    for row in changes:
        row["source"] = _t("config_apply_new_task_cli_defaults_cli_new_task_defaults", p0=f"{row['path']}")
    return candidate, changes


def create_new_cli_config(
    manager: ConfigManager,
    overrides: Sequence[str],
    set_file: Path | None,
) -> tuple[dict[str, Any], Path]:
    all_overrides = _collect_cli_overrides(overrides, set_file)
    if not all_overrides:
        raise ConfigError(
            _t("config_create_new_cli_config_new_requires_at_least_one_set_parameter")
        )
    config = manager.initial()
    config, changes = manager.apply_overrides(config, all_overrides)
    explicit_paths = {row["path"] for row in changes}
    config, derived_changes = _apply_new_task_cli_defaults(
        manager, config, explicit_paths
    )
    changes.extend(derived_changes)
    config.setdefault("draft_state", {})["pending_overrides"] = changes

    errors = validate_config(config)
    if errors:
        raise ConfigError(_t("config_create_new_cli_config_cli_new_task_configuration_incomplete_invalid") + "\n- ".join(errors))
    return config, manager.temporary_path("new_cli")
