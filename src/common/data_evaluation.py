#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Canonical datasets, preprocessing and classification evaluation.

Responsibilities
----------------
- Read supported payloads and align sample, feature and label contracts.
- Build loaders and evaluate prediction bundles with explicit metric rules.
"""

from __future__ import annotations

from common.cli_help import t as _project_message

import contextlib
import csv
import dataclasses
import hashlib
import json
import math
import os
import pickle
import shlex
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, MutableMapping, Sequence

from common.cli_help import format_exception, resolve_input_path

import torch
from torch.utils.data import DataLoader, Dataset, Sampler


_MESSAGES: dict[str, dict[str, str]] | None = None
_CONFIG_FILE = Path(__file__).resolve().with_name("translations.json")


# ==========================
# Interface language and translation catalog
#
# Validate the adjacent bilingual catalog once, maintain process-local language
# state, resolve early CLI language selection, and render named templates for
# every interactive and command-line workflow.
# ==========================
def _load() -> dict[str, dict[str, str]]:
    """Load and validate the complete bilingual message catalog.

    Returns
    -------
    dict
        Mapping from stable semantic keys to English and Chinese messages.

    Raises
    ------
    ValueError
        If the catalog is not an object or contains an incomplete entry.
    """
    global _MESSAGES
    if _MESSAGES is None:
        from common.cli_help import load_catalog
        payload = load_catalog(_CONFIG_FILE)
        if not isinstance(payload, dict):
            raise ValueError(_project_message('project_check_002'))
        for key, entry in payload.items():
            if not isinstance(entry, dict) or not all(
                isinstance(entry.get(language), str) for language in ("en", "cn")
            ):
                raise ValueError(f"translations.json has no complete en/cn entry: {key}")
        _MESSAGES = payload
    return _MESSAGES


def set_language(language=None) -> None:
    """Delegate explicit language selection to the shared interface state."""
    from common.cli_help import set_language as select_language
    select_language(language)


def get_language() -> str:
    """Read the shared interface language without creating local state."""
    from common.cli_help import language
    return language()


def language_from_argv(arguments: Sequence[str] | None = None) -> str:
    """Resolve ``--lang`` before constructing the complete CLI parser.

    Parameters
    ----------
    arguments : sequence of str or None
        Explicit arguments, or ``sys.argv[1:]`` when omitted.

    Returns
    -------
    str
        The current session language when absent, otherwise the supplied language.
    """
    values = list(sys.argv[1:] if arguments is None else arguments)
    for index, value in enumerate(values):
        if value == "--lang" and index + 1 < len(values):
            return values[index + 1]
        if value.startswith("--lang="):
            return value.split("=", 1)[1]
    return get_language()


def t(message_key: str, **values: Any) -> str:
    """Render a message using the shared JSON catalog and active language."""
    from common.cli_help import t as translate
    return translate(message_key, **values)


def validate_catalog() -> None:
    """Eagerly load and validate every bilingual catalog entry."""
    _load()


_t = t


# ==========================
# Canonical data structures and deterministic sampling
#
# Describe inferred input/label contracts, preserve raw split metadata, bundle
# normalized datasets, and provide epoch-addressable reproducible shuffling.
# ==========================
class DataError(ValueError):
    """Raised when loading, mapping, inference, or preprocessing fails."""

    pass


@dataclasses.dataclass(frozen=True)
class InputSpec:
    """Describe the model-input structure inferred from one dataset.

    Attributes
    ----------
    input_format : {'BF', 'BLD', 'BCHW'}
        Canonical model-facing layout.
    sample_shape : tuple of int
        Shape of one sample before batching.
    dim_in : int
        Feature or channel dimension passed to the selected model route.
    token_count : int or None
        Fixed sequence/position count when applicable.
    channels, height, width : int or None
        BCHW dimensions when spatial input is used.
    variable_shape : bool
        Whether samples require padded collation and a validity mask.
    """

    input_format: str
    sample_shape: tuple[int, ...]
    dim_in: int
    token_count: int | None = None
    channels: int | None = None
    height: int | None = None
    width: int | None = None
    variable_shape: bool = False


@dataclasses.dataclass(frozen=True)
class LabelSpec:
    """Describe the canonical label contract.

    Attributes
    ----------
    task_type : {'single_label', 'multi_label'}
        Classification semantics used by loss and metric code.
    num_classes : int
        Width of the model output.
    label_names : tuple of str
        Class names in model-output order.
    mapping : dict
        Original-label to contiguous-index mapping when normalization is needed.
    """

    task_type: str
    num_classes: int
    label_names: tuple[str, ...]
    mapping: dict[str, int]


@dataclasses.dataclass
class RawSplit:
    """Hold one loaded split before canonical tensor conversion.

    Attributes
    ----------
    name : str
        Logical split name such as train, validation, or test.
    source_path : Path
        Resolved source file used for auditing and reproducibility.
    x, y, mask : Any
        Raw features, optional labels, and optional validity mask.
    sample_ids : list
        Stable identifiers aligned with samples.
    metadata : dict
        Loader- and source-specific information retained for inspection.
    """

    name: str
    source_path: Path
    x: Any
    y: Any | None
    mask: Any | None
    sample_ids: list[Any]
    metadata: dict[str, Any]


@dataclasses.dataclass
class DatasetBundle:
    """Bundle canonical Train, Validation, optional Test, and fitted metadata.

    Attributes
    ----------
    train, validation, test : CanonicalDataset or None
        Model-ready splits; Test may be absent.
    input_spec : InputSpec
        Shared input contract verified across all configured splits.
    label_spec : LabelSpec
        Train-derived label contract applied to Validation and Test.
    preprocessing_state : dict
        Train-only normalization or encoder state reused by other splits.
    """

    train: "CanonicalDataset | None"
    validation: "CanonicalDataset | None"
    test: "CanonicalDataset | None"
    input_spec: InputSpec
    label_spec: LabelSpec
    preprocessing_state: dict[str, Any]


class EpochSeededRandomSampler(Sampler[int]):
    """Generate a deterministic sample permutation for each training epoch.

    Parameters
    ----------
    data_source : Dataset
        Dataset whose indices are shuffled.
    seed : int
        Global training seed. Epoch number is added before permutation.

    Notes
    -----
    Calling ``set_epoch`` before iteration reproduces the same order after a
    process restart, independent of DataLoader worker state.
    """

    def __init__(self, data_source: Dataset, seed: int):
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(len(self.data_source), generator=generator).tolist())

    def __len__(self) -> int:
        return len(self.data_source)


# ==========================
# Source-file loading
#
# Read tensor, array, HDF5, Parquet, delimited-table, and pickle-compatible
# payloads without imposing the final field or shape interpretation.
# ==========================
def _tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        result = value.detach().cpu()
    else:
        try:
            result = torch.as_tensor(value)
        except Exception as exc:
            raise DataError(_t("data_tensor_could_not_convert_tensor", p0=f'{type(value).__name__}', p1=format_exception(exc))) from exc
    return result.to(dtype=dtype) if dtype is not None else result


def _python_scalar(value: Any) -> Any:
    if isinstance(value, torch.Tensor) and value.numel() == 1:
        return value.item()
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            pass
    return value











def load_file(path: str | os.PathLike[str], data_config: Mapping[str, Any]) -> Any:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    started = time.monotonic()
    size_mb = source.stat().st_size / (1024 * 1024)
    print(_t("data_load_file_data_loading_starting_mib", p0=f'{source}', p1=f'{size_mb:.1f}'), flush=True)
    try:
        payload = _load_file_payload(source, data_config)
    except BaseException:
        print(
            _t("data_load_file_data_loading_failed_elapsed_s", p0=f'{source.name}', p1=f'{time.monotonic() - started:.1f}'),
            flush=True,
        )
        raise
    print(
        _t("data_load_file_data_loading_complete_took_s", p0=f'{source.name}', p1=f'{time.monotonic() - started:.1f}'),
        flush=True,
    )
    return payload


def _load_file_payload(source: Path, data_config: Mapping[str, Any]) -> Any:
    from common.datasets.dataset_process import read_source
    import pandas as pd
    payload = read_source(source)
    return _load_tabular_from_frame(payload, data_config) if isinstance(payload, pd.DataFrame) else payload


def _load_tabular_from_frame(
    frame: Any, config: Mapping[str, Any]
) -> Mapping[str, Any]:
    columns = list(frame.columns)
    feature_columns = list(config.get("feature_columns") or [])
    label_columns = list(config.get("label_columns") or [])
    id_key = config.get("field_map", {}).get("sample_id", "sample_id")
    y_key = config.get("field_map", {}).get("y", "y")
    if not label_columns and y_key in columns:
        label_columns = [y_key]
    if not feature_columns:
        feature_columns = [c for c in columns if c not in set(label_columns) | {id_key}]
    result: dict[str, Any] = {"x": frame[feature_columns].to_numpy()}
    if label_columns:
        y = frame[label_columns].to_numpy()
        result["y"] = y[:, 0] if len(label_columns) == 1 else y
    if id_key in columns:
        result["sample_id"] = frame[id_key].tolist()
    return result


# ==========================
# Field mapping and structural inference
#
# Extract configured fields, align sample identifiers, infer canonical input
# layout, and derive the Train label contract without using Test information.
# ==========================
def _lookup(payload: Any, key: str | None, aliases: Sequence[str]) -> Any:
    if key and isinstance(payload, Mapping) and key in payload:
        return payload[key]
    if isinstance(payload, Mapping):
        for alias in aliases:
            if alias in payload:
                return payload[alias]
    if isinstance(payload, Dataset):
        for attribute in (key, *aliases):
            if attribute and hasattr(payload, attribute):
                return getattr(payload, attribute)
    return None


def map_payload(
    payload: Any,
    name: str,
    source: Path,
    data_config: Mapping[str, Any],
    *,
    labels_required: bool,
) -> RawSplit:
    field_map = data_config.get("field_map", {})
    if (
        isinstance(payload, (tuple, list))
        and len(payload) in {2, 3, 4}
        and not (payload and isinstance(payload[0], Mapping))
    ):
        x = payload[0]
        y = payload[1] if len(payload) >= 2 else None
        mask = payload[2] if len(payload) >= 3 else None
        ids = payload[3] if len(payload) >= 4 else None
    elif isinstance(payload, list) and payload and isinstance(payload[0], Mapping):
        x_key = field_map.get("x", "x")
        y_key = field_map.get("y", "y")
        mask_key = field_map.get("mask", "mask")
        id_key = field_map.get("sample_id", "sample_id")
        x = [row[x_key] for row in payload]
        y = (
            [row[y_key] for row in payload]
            if all(y_key in row for row in payload)
            else None
        )
        mask = (
            [row[mask_key] for row in payload]
            if all(mask_key in row for row in payload)
            else None
        )
        ids = [row.get(id_key, i) for i, row in enumerate(payload)]
    else:
        x = _lookup(
            payload, field_map.get("x"), ("x", "X", "features", "data", "inputs")
        )
        y = _lookup(
            payload, field_map.get("y"), ("y", "Y", "labels", "target", "targets")
        )
        mask = _lookup(
            payload, field_map.get("mask"), ("mask", "attention_mask", "valid_mask")
        )
        ids = _lookup(
            payload,
            field_map.get("sample_id"),
            ("sample_id", "sample_ids", "id", "ids", "global_ids"),
        )
        if x is None and not isinstance(payload, Mapping):
            x = payload
    if x is None:
        raise DataError(_t("data_map_payload_feature_field_not_found_check_data_field", p0=f'{name}'))
    if labels_required and y is None:
        raise DataError(_t("data_map_payload_training_evaluation_data_must_contain_labels", p0=f'{name}'))
    count = len(x)
    if y is not None and len(y) != count:
        raise DataError(_t("data_map_payload_x_y_samples_do_not_match_vs", p0=f'{name}', p1=f'{count}', p2=f'{len(y)}'))
    if mask is not None and len(mask) != count:
        raise DataError(_t("data_map_payload_mask_sample_size_does_not_match_x", p0=f'{name}'))
    sample_ids = (
        list(range(count)) if ids is None else [_python_scalar(value) for value in ids]
    )
    if len(sample_ids) != count:
        raise DataError(_t("data_map_payload_sample_id_count_does_not_match_x", p0=f'{name}'))
    metadata = {"payload_type": type(payload).__name__}
    if isinstance(payload, Mapping):
        metadata.update(payload.get("metadata", {}))
        metadata["available_fields"] = [
            str(key) for key in payload.keys() if not str(key).startswith("_")
        ]
        if payload.get("_columns") is not None:
            metadata["columns"] = [str(value) for value in payload["_columns"]]
    return RawSplit(name, source, x, y, mask, sample_ids, metadata)


def _sample_shape(x: Any, index: int = 0) -> tuple[int, ...]:
    return tuple(_tensor(x[index]).shape)


def infer_input_spec(
    x: Any, declared: str | None = None, *, scan_limit: int | None = 64
) -> InputSpec:
    if len(x) == 0:
        raise DataError(_t("data_infer_input_spec_dataset_empty"))
    count = len(x) if scan_limit is None else min(len(x), int(scan_limit))
    shapes = [_sample_shape(x, i) for i in range(count)]
    first = shapes[0]
    variable = any(shape != first for shape in shapes[1:])
    if declared:
        fmt = str(declared).upper().strip()
    else:
        fmt = {1: "BF", 2: "BLD", 3: "BCHW"}.get(len(first), "")
    if fmt not in {"BF", "BLD", "BCHW"}:
        raise DataError(_t("data_infer_input_spec_cannot_infer_bf_bld_bchw_single_sample", p0=f'{first}'))
    expected_rank = {"BF": 1, "BLD": 2, "BCHW": 3}[fmt]
    if len(first) != expected_rank:
        raise DataError(_t("data_infer_input_spec_declared_format_requires_sample_rank_actual_rank", p0=f'{fmt}', p1=f'{expected_rank}', p2=f'{first}'))
    if fmt == "BF":
        if variable:
            raise DataError(_t("data_infer_input_spec_bf_feature_length_must_fixed"))
        return InputSpec(
            fmt, first, int(first[0]), token_count=int(first[0]), variable_shape=False
        )
    if fmt == "BLD":
        dims = {shape[-1] for shape in shapes}
        if len(dims) != 1:
            raise DataError(_t("data_infer_input_spec_bld_final_dimension_d_must_fixed"))
        return InputSpec(
            fmt,
            first,
            int(first[-1]),
            token_count=int(first[0]),
            variable_shape=variable,
        )
    channels = {shape[0] for shape in shapes}
    if len(channels) != 1:
        raise DataError(_t("data_infer_input_spec_number_bchw_channels_c_must_fixed"))
    return InputSpec(
        fmt,
        first,
        int(first[0]),
        channels=int(first[0]),
        height=int(first[1]),
        width=int(first[2]),
        variable_shape=variable,
    )


def _normalize_single_labels(
    values: Any, mapping: dict[str, int] | None = None
) -> tuple[torch.Tensor, dict[str, int]]:
    if isinstance(values, torch.Tensor) and values.ndim == 2:
        if (
            values.shape[1] <= 1
            or not torch.all((values == 0) | (values == 1))
            or not torch.all(values.sum(1) == 1)
        ):
            raise DataError(_t("data_normalize_single_labels_single_label_2_d_one_hot_targets"))
        return values.argmax(1).to(torch.long), mapping or {
            str(i): i for i in range(values.shape[1])
        }
    items = (
        values.detach().cpu().tolist()
        if isinstance(values, torch.Tensor)
        else list(values)
    )
    if mapping is None:
        unique = sorted({str(v) for v in items})
        mapping = {label: i for i, label in enumerate(unique)}
    unknown = sorted({str(v) for v in items if str(v) not in mapping})
    if unknown:
        raise DataError(_t("data_normalize_single_labels_validation_test_contains_label_not_defined_train", p0=f'{unknown[:10]}'))
    return torch.tensor([mapping[str(v)] for v in items], dtype=torch.long), dict(
        mapping
    )


def _normalize_multi_labels(values: Any, width: int | None = None) -> torch.Tensor:
    tensor = _tensor(values, dtype=torch.float32)
    if tensor.ndim != 2:
        raise DataError(_t("data_normalize_multi_labels_multi_label_y_must_have_shape_n", p0=f'{tuple(tensor.shape)}'))
    if width is not None and tensor.shape[1] != width:
        raise DataError(_t("data_normalize_multi_labels_multi_label_class_width_mismatch_vs", p0=f'{tensor.shape[1]}', p1=f'{width}'))
    if not bool(torch.all((tensor == 0) | (tensor == 1))):
        raise DataError(_t("data_normalize_multi_labels_multi_label_targets_must_0_1_multi"))
    return tensor


# ==========================
# Canonical dataset and variable-shape collation
#
# Convert heterogeneous raw samples into the stable ``x/y/mask/sample_id``
# contract consumed by every model and evaluation path.
# ==========================
class CanonicalDataset(Dataset):
    """Expose heterogeneous source data through one model-facing sample map.

    Parameters
    ----------
    raw : RawSplit
        Loaded split containing raw features, labels, masks, and identifiers.
    y : Tensor or None
        Canonical label tensor aligned with ``raw.x``.
    input_spec : InputSpec
        Expected BF, BLD, or BCHW sample structure.
    preprocessing_state : mapping
        Train-fitted normalization state applied without refitting.
    nan_policy : {'error', 'zero'}
        Action applied when non-finite feature values are encountered.

    Returns
    -------
    dict
        Each indexed sample contains ``x`` and ``sample_id`` plus optional
        ``y`` and ``mask`` entries.
    """

    def __init__(
        self,
        raw: RawSplit,
        y: torch.Tensor | None,
        input_spec: InputSpec,
        preprocessing_state: Mapping[str, Any],
        nan_policy: str = "error",
    ):
        self.name = raw.name
        self.source_path = raw.source_path
        self.x = raw.x
        self.y = y
        self.mask = raw.mask
        self.sample_ids = raw.sample_ids
        self.input_spec = input_spec
        self.preprocessing_state = dict(preprocessing_state)
        self.nan_policy = str(nan_policy)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> dict[str, Any]:
        x = _tensor(self.x[index], dtype=torch.float32)
        if not bool(torch.isfinite(x).all()):
            if self.nan_policy == "zero":
                x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                raise DataError(_t("data_getitem_sample_contains_nan_inf", p0=f'{self.name}', p1=f'{index}'))
        state = self.preprocessing_state
        mode = state.get("mode", "none")
        if mode == "zscore":
            mean = torch.tensor(state["mean"], dtype=x.dtype)
            std = torch.tensor(state["std"], dtype=x.dtype)
            if self.input_spec.input_format == "BCHW":
                mean, std = mean.view(-1, 1, 1), std.view(-1, 1, 1)
            x = (x - mean) / std.clamp_min(1e-8)
        elif mode == "minmax":
            minimum = torch.tensor(state["min"], dtype=x.dtype)
            maximum = torch.tensor(state["max"], dtype=x.dtype)
            if self.input_spec.input_format == "BCHW":
                minimum, maximum = minimum.view(-1, 1, 1), maximum.view(-1, 1, 1)
            x = (x - minimum) / (maximum - minimum).clamp_min(1e-8)
        item: dict[str, Any] = {"x": x, "sample_id": self.sample_ids[index]}
        if self.y is not None:
            item["y"] = self.y[index]
        if self.mask is not None:
            item["mask"] = _tensor(self.mask[index], dtype=torch.bool)
        return item


def _fit_preprocessing(
    raw_x: Any, mode: str, input_format: str, source: Path, nan_policy: str = "error"
) -> dict[str, Any]:
    mode = str(mode).lower().strip()
    if mode == "none":
        return {
            "mode": "none",
            "input_format": input_format,
            "train_source": str(source.resolve()),
        }
    try:
        tensor = _tensor(raw_x, dtype=torch.float32)
    except DataError as exc:
        raise DataError(
            _t("data_fit_preprocessing_variable_shaped_data_does_not_currently_support")
        ) from exc
    if not bool(torch.isfinite(tensor).all()):
        if nan_policy == "zero":
            tensor = torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            raise DataError(_t("data_fit_preprocessing_training_features_contain_nan_inf_cannot_normalized"))
    if input_format == "BF":
        reduce_dims = (0,)
    elif input_format == "BLD":
        reduce_dims = (0, 1)
    else:
        reduce_dims = (0, 2, 3)
    identity = {"input_format": input_format, "train_source": str(source.resolve())}
    if mode == "zscore":
        return {
            "mode": mode,
            **identity,
            "mean": tensor.mean(reduce_dims).tolist(),
            "std": tensor.std(reduce_dims, unbiased=False).clamp_min(1e-8).tolist(),
        }
    if mode == "minmax":
        minimum = tensor.amin(reduce_dims)
        maximum = tensor.amax(reduce_dims)
        return {
            "mode": mode,
            **identity,
            "min": minimum.tolist(),
            "max": maximum.tolist(),
        }
    raise DataError(_t("data_fit_preprocessing_unsupported_normalization", p0=f'{mode}'))


def _pad_bld(
    values: list[torch.Tensor], masks: list[torch.Tensor | None]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    max_l = max(v.shape[0] for v in values)
    dim = values[0].shape[1]
    batch = torch.zeros(len(values), max_l, dim, dtype=values[0].dtype)
    out_mask = torch.zeros(len(values), max_l, dtype=torch.bool)
    for i, value in enumerate(values):
        length = value.shape[0]
        batch[i, :length] = value
        out_mask[i, :length] = True if masks[i] is None else masks[i][:length]
    return batch, out_mask


def _pad_bchw(
    values: list[torch.Tensor], masks: list[torch.Tensor | None]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    max_h = max(v.shape[1] for v in values)
    max_w = max(v.shape[2] for v in values)
    channels = values[0].shape[0]
    batch = torch.zeros(len(values), channels, max_h, max_w, dtype=values[0].dtype)
    out_mask = torch.zeros(len(values), max_h, max_w, dtype=torch.bool)
    for i, value in enumerate(values):
        h, w = value.shape[1:]
        batch[i, :, :h, :w] = value
        out_mask[i, :h, :w] = (
            True if masks[i] is None else masks[i][..., :h, :w].squeeze(0)
        )
    return batch, out_mask


def collate_canonical(items: list[dict[str, Any]]) -> dict[str, Any]:
    xs = [item["x"] for item in items]
    masks = [item.get("mask") for item in items]
    same = all(tuple(x.shape) == tuple(xs[0].shape) for x in xs)
    if same:
        x = torch.stack(xs)
        mask = (
            None
            if all(m is None for m in masks)
            else torch.stack(
                [
                    torch.ones(
                        xs[i].shape[0] if xs[i].ndim in {1, 2} else xs[i].shape[1:],
                        dtype=torch.bool,
                    )
                    if m is None
                    else m
                    for i, m in enumerate(masks)
                ]
            )
        )
    elif xs[0].ndim == 2:
        x, mask = _pad_bld(xs, masks)
    elif xs[0].ndim == 3:
        x, mask = _pad_bchw(xs, masks)
    else:
        raise DataError(_t("data_collate_canonical_only_bld_bchw_supports_variable_length_variable"))
    result: dict[str, Any] = {
        "x": x,
        "mask": mask,
        "sample_id": [item["sample_id"] for item in items],
    }
    if "y" in items[0]:
        result["y"] = torch.stack([item["y"] for item in items])
    return result


# ==========================
# End-to-end data pipeline
#
# Inspect configured splits, fit Train-only metadata, enforce cross-split
# consistency, construct canonical datasets, and build reproducible loaders.
# ==========================
class DataPipeline:
    """Prepare all datasets and loaders required by one task.

    Parameters
    ----------
    config : mutable mapping
        Validated task configuration. Derived inspection and preprocessing
        metadata are written back for persistence and reproducibility.

    Main operations
    ---------------
    ``inspect`` reports one source without training. ``prepare`` loads Train,
    Validation, and optional Test; fits labels and preprocessing on Train only;
    and returns a :class:`DatasetBundle`. ``loaders`` builds deterministic
    Train and ordered evaluation DataLoaders from that bundle.
    """

    def __init__(self, config: MutableMapping[str, Any]):
        self.config = config
        self.data_config = config["data"]

    # Raw field extraction and per-split structural inspection.
    def load_raw(
        self, name: str, path: str | os.PathLike[str], *, labels_required: bool
    ) -> RawSplit:
        source = resolve_input_path(path)
        payload = load_file(source, self.data_config)
        return map_payload(
            payload, name, source, self.data_config, labels_required=labels_required
        )

    def inspect(
        self,
        path: str | os.PathLike[str],
        *,
        full: bool = False,
        labels_required: bool = False,
        payload: Any = None,
    ) -> dict[str, Any]:
        if payload is None:
            raw = self.load_raw("inspect", path, labels_required=labels_required)
        else:
            raw = map_payload(payload, "inspect", resolve_input_path(path),
                              self.data_config, labels_required=labels_required)
        spec = infer_input_spec(
            raw.x, self.data_config.get("input_format"), scan_limit=None if full else 64
        )
        indices = range(len(raw.x)) if full else range(min(len(raw.x), 64))
        nonfinite = 0
        shapes: set[tuple[int, ...]] = set()
        for i in indices:
            tensor = _tensor(raw.x[i], dtype=torch.float32)
            shapes.add(tuple(tensor.shape))
            nonfinite += int((~torch.isfinite(tensor)).sum().item())
        report: dict[str, Any] = {
            "path": str(raw.source_path),
            "sample_count": len(raw.x),
            "input_spec": dataclasses.asdict(spec),
            "sampled_shapes": [list(x) for x in sorted(shapes)],
            "nonfinite_count_scanned": nonfinite,
            "scan_mode": "full" if full else "quick",
            "has_labels": raw.y is not None,
            "has_mask": raw.mask is not None,
            "has_sample_ids": raw.sample_ids != list(range(len(raw.x))),
            "source_metadata": raw.metadata,
        }
        if raw.y is not None:
            try:
                y = _tensor(raw.y)
                report["label_shape"] = list(y.shape)
                report["label_dtype"] = str(y.dtype)
                if y.ndim == 2:
                    report["zero_label_rows"] = int((y.sum(1) == 0).sum().item())
                    report["label_positive_counts"] = y.sum(0).tolist()
                else:
                    values, counts = torch.unique(y, return_counts=True)
                    report["label_counts"] = {
                        str(v.item()): int(c.item()) for v, c in zip(values, counts)
                    }
            except Exception:
                report["label_python_type"] = type(raw.y).__name__
        return report

    # Train-only fitting, label normalization, and canonical dataset wrapping.
    def prepare(self) -> DatasetBundle:
        train_path = self.data_config.get("train_path")
        val_path = self.data_config.get("validation_path")
        if not train_path or not val_path:
            raise DataError(_t("data_prepare_train_validation_paths_both_required"))
        train = self.load_raw("train", train_path, labels_required=True)
        validation = self.load_raw("validation", val_path, labels_required=True)
        test = None
        if self.data_config.get("test_path"):
            test = self.load_raw(
                "test",
                self.data_config["test_path"],
                labels_required=True,
            )
        declared = self.data_config.get("input_format")
        train_spec = infer_input_spec(train.x, declared, scan_limit=None)
        val_spec = infer_input_spec(validation.x, declared, scan_limit=None)
        test_spec = (
            infer_input_spec(test.x, declared, scan_limit=None) if test else None
        )
        if (
            val_spec.input_format != train_spec.input_format
            or val_spec.dim_in != train_spec.dim_in
        ):
            raise DataError(_t("data_prepare_train_does_not_match_validation_input_format"))
        if test_spec and (
            test_spec.input_format != train_spec.input_format
            or test_spec.dim_in != train_spec.dim_in
        ):
            raise DataError(_t("data_prepare_test_does_not_match_train_input_format"))
        task_type = self.config["task"]["type"]
        names = tuple(str(x) for x in self.data_config.get("label_names") or train.metadata.get("label_names") or [])
        mapping: dict[str, int] = {}
        if task_type == "single_label":
            encoded = {str(i): i for i in range(len(names))} if train.metadata.get("label_names") else None
            train_y, mapping = _normalize_single_labels(train.y, encoded)
            val_y, _ = _normalize_single_labels(validation.y, mapping)
            test_y = _normalize_single_labels(test.y, mapping)[0] if test else None
            num_classes = len(mapping)
            if names and len(names) != num_classes:
                raise DataError(_t("data_prepare_label_names_count_does_not_match_number"))
            if not names:
                inverse = sorted(mapping.items(), key=lambda item: item[1])
                names = tuple(label for label, _ in inverse)
        else:
            train_y = _normalize_multi_labels(train.y)
            num_classes = int(train_y.shape[1])
            val_y = _normalize_multi_labels(validation.y, num_classes)
            test_y = _normalize_multi_labels(test.y, num_classes) if test else None
            mapping = {str(i): i for i in range(num_classes)}
            if names and len(names) != num_classes:
                raise DataError(_t("data_prepare_label_names_count_does_not_match_multi"))
            if not names:
                names = tuple(str(i) for i in range(num_classes))
        saved_state = dict(self.data_config.get("preprocessing_state") or {})
        mode = str(self.data_config.get("normalization", "none"))
        if (
            saved_state.get("mode") == mode
            and saved_state.get("input_format") == train_spec.input_format
            and saved_state.get("train_source")
            and resolve_input_path(saved_state["train_source"]) == train.source_path.resolve()
        ):
            state = saved_state
        else:
            state = _fit_preprocessing(
                train.x,
                mode,
                train_spec.input_format,
                train.source_path,
                self.data_config.get("nan_policy", "error"),
            )
        self.data_config["input_format"] = train_spec.input_format
        self.data_config["format_source"] = (
            self.data_config.get("format_source") or "user_confirmed"
        )
        self.data_config["label_names"] = list(names)
        self.data_config["label_mapping"] = mapping
        self.data_config["input_spec"] = dataclasses.asdict(train_spec)
        self.data_config["preprocessing_state"] = state
        label_spec = LabelSpec(task_type, num_classes, names, mapping)
        return DatasetBundle(
            CanonicalDataset(
                train,
                train_y,
                train_spec,
                state,
                self.data_config.get("nan_policy", "error"),
            ),
            CanonicalDataset(
                validation,
                val_y,
                train_spec,
                state,
                self.data_config.get("nan_policy", "error"),
            ),
            CanonicalDataset(
                test,
                test_y,
                train_spec,
                state,
                self.data_config.get("nan_policy", "error"),
            )
            if test
            else None,
            train_spec,
            label_spec,
            state,
        )

    def prepare_test(self, input_metadata: Mapping[str, Any], *, split: str = 'test') -> DatasetBundle:
        """Load Test using the trained input, label, and preprocessing contracts."""
        test_path = self.data_config.get('validation_path' if split == 'val' else split + '_path')
        if not test_path:
            raise DataError(_t("prediction_test_required"))
        raw = self.load_raw(split, test_path, labels_required=True)
        recorded = input_metadata or self.data_config.get("input_spec")
        if not recorded:
            raise DataError(_t("prediction_metadata_missing"))
        values = dict(recorded)
        values["sample_shape"] = tuple(values["sample_shape"])
        spec = InputSpec(**values)
        observed = infer_input_spec(raw.x, spec.input_format, scan_limit=None)
        if observed.input_format != spec.input_format or observed.dim_in != spec.dim_in:
            raise DataError(_t("data_prepare_test_does_not_match_train_input_format"))
        names = tuple(str(x) for x in self.data_config.get("label_names") or [])
        if not names:
            raise DataError(_t("prediction_metadata_missing"))
        task_type = self.config["task"]["type"]
        mapping = self.data_config.get("label_mapping")
        if mapping is None:
            # Legacy tasks used numeric class indices or original label names.
            if task_type == "multi_label" or (isinstance(raw.y, torch.Tensor) and raw.y.ndim == 2):
                mapping = {str(i): i for i in range(len(names))}
            else:
                items = raw.y.tolist() if isinstance(raw.y, torch.Tensor) else list(raw.y)
                numeric = all(str(item).isdigit() for item in items)
                keys = (sorted(str(i) for i in range(len(names)))
                        if numeric and not all(name.isdigit() for name in names) else names)
                mapping = {name: i for i, name in enumerate(keys)}
        mapping = {str(key): int(value) for key, value in mapping.items()}
        labels = (_normalize_single_labels(raw.y, mapping)[0]
                  if task_type == "single_label"
                  else _normalize_multi_labels(raw.y, len(names)))
        state = dict(self.data_config.get("preprocessing_state") or {})
        mode = self.data_config.get("normalization", "none")
        if mode != "none" and (state.get("mode") != mode or
                               state.get("input_format") != spec.input_format):
            raise DataError(_t("prediction_preprocessing_missing"))
        test = CanonicalDataset(raw, labels, spec, state,
                                self.data_config.get("nan_policy", "error"))
        return DatasetBundle(None, None, test, spec,
                             LabelSpec(task_type, len(names), names, mapping), state)

    def prepare_action(self, input_metadata: Mapping[str, Any], splits: Sequence[str]) -> DatasetBundle:
        """Load selected drawing splits with the saved training contracts."""
        selected = {}
        basis = None
        for split in dict.fromkeys(splits):
            if split not in {'train', 'val', 'test'}:
                raise DataError(_t('workflow_unknown_field', field=split))
            basis = self.prepare_test(input_metadata, split=split)
            selected[split] = basis.test
        if basis is None:
            raise DataError(_t('workflow_required_field', field='split'))
        return DatasetBundle(selected.get('train'), selected.get('val'), selected.get('test'),
                             basis.input_spec, basis.label_spec, basis.preprocessing_state)

    def test_loader(self, bundle: DatasetBundle) -> DataLoader:
        """Build an ordered Test loader without accessing Train or Validation."""
        runtime = self.config["runtime"]
        workers = int(runtime.get("num_workers", 0))
        options = {
            "num_workers": workers,
            "pin_memory": bool(runtime.get("pin_memory", False)) and torch.cuda.is_available(),
            "persistent_workers": bool(runtime.get("persistent_workers", False)) and workers > 0,
            "collate_fn": collate_canonical,
        }
        if workers > 0:
            options["prefetch_factor"] = int(runtime.get("prefetch_factor", 2))
        return DataLoader(bundle.test,
                          batch_size=int(self.config["training"]["evaluation_batch_size"]),
                          shuffle=False, drop_last=False, **options)

    # DataLoader construction separates shuffled Train from ordered evaluation.
    def loaders(
        self, bundle: DatasetBundle
    ) -> tuple[DataLoader, DataLoader, DataLoader | None]:
        runtime = self.config["runtime"]
        training = self.config["training"]
        workers = int(runtime.get("num_workers", 0))
        common: dict[str, Any] = {
            "num_workers": workers,
            "pin_memory": bool(runtime.get("pin_memory", False))
            and torch.cuda.is_available(),
            "persistent_workers": bool(runtime.get("persistent_workers", False))
            and workers > 0,
            "collate_fn": collate_canonical,
        }
        if workers > 0:
            common["prefetch_factor"] = int(runtime.get("prefetch_factor", 2))
        sampler = EpochSeededRandomSampler(bundle.train, int(training["seed"]))
        train_loader = DataLoader(
            bundle.train,
            batch_size=int(training["physical_batch_size"]),
            sampler=sampler,
            shuffle=False,
            drop_last=False,
            **common,
        )
        val_loader = DataLoader(
            bundle.validation,
            batch_size=int(training["evaluation_batch_size"]),
            shuffle=False,
            drop_last=False,
            **common,
        )
        test_loader = (
            None
            if bundle.test is None
            else DataLoader(
                bundle.test,
                batch_size=int(training["evaluation_batch_size"]),
                shuffle=False,
                drop_last=False,
                **common,
            )
        )
        return train_loader, val_loader, test_loader


# ==========================
# Cross-split and evaluation-configuration validation
#
# Require matching input and label contracts across Train, Validation, and
# optional Test, then reject metrics or thresholds invalid for the task type.
# ==========================
def validate_cross_split(reports: Sequence[Mapping[str, Any]]) -> list[str]:
    errors: list[str] = []
    if not reports:
        return errors
    first = reports[0]["input_spec"]
    for report in reports[1:]:
        spec = report["input_spec"]
        if spec["input_format"] != first["input_format"]:
            errors.append(
                _t("data_validate_cross_split_inconsistent_input_format_vs", p0=f"{first['input_format']}", p1=f"{spec['input_format']}")
            )
        if spec["dim_in"] != first["dim_in"]:
            errors.append(_t("data_validate_cross_split_dim_inconsistency_vs", p0=f"{first['dim_in']}", p1=f"{spec['dim_in']}"))
    return errors


def validate_evaluation_configuration(config: Mapping[str, Any], task_type: str | None) -> list[str]:
    errors: list[str] = []
    metrics = config.get("evaluation", {}).get("metrics", [])
    if not isinstance(metrics, list) or not all(isinstance(x, str) for x in metrics):
        errors.append(_t("data_validate_evaluation_configuration_evaluation_metrics_must_list_strings"))
    valid_metrics = {
        "single_label": {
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
        },
        "multi_label": {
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
        },
    }
    if task_type in valid_metrics and isinstance(metrics, list):
        unknown_metrics = sorted(set(metrics) - valid_metrics[task_type])
        if unknown_metrics:
            errors.append(_t("data_validate_evaluation_configuration_evaluation_metrics_not_supported", p0=f'{task_type}', p1=f'{unknown_metrics}'))
        available_for_selection = (
            set(metrics)
            | {f"validation.{name}" for name in metrics}
            | {"loss", "validation.loss"}
        )
        selection_rules = (
            config.get("training", {}).get("checkpoint_selection", {}).get("rules", [])
        )
        if not selection_rules:
            errors.append(_t("data_validate_evaluation_configuration_training_checkpoint_selection_rules_cannot_empty"))
        for index, rule in enumerate(selection_rules):
            metric = str(rule.get("metric", ""))
            if metric not in available_for_selection:
                errors.append(
                    _t("data_validate_evaluation_configuration_checkpoint_selection_rules_metric_not_enabled", p0=f'{index}', p1=f'{metric}')
                )
            if rule.get("mode") not in {"min", "max"}:
                errors.append(_t("data_validate_evaluation_configuration_checkpoint_selection_rules_mode_must_min_max", p0=f'{index}'))
        monitor = str(config.get("scheduler", {}).get("monitor", "validation.loss"))
        if (
            str(config.get("scheduler", {}).get("type", "")).lower()
            == "reducelronplateau"
            and monitor not in available_for_selection
        ):
            errors.append(_t("data_validate_evaluation_configuration_reducelronplateau_monitor_metric_not_enabled", p0=f'{monitor}'))
    threshold = config.get("evaluation", {}).get("threshold", {})
    if threshold.get("mode") not in {"fixed", "validation_global"}:
        errors.append(_t("data_validate_evaluation_configuration_evaluation_threshold_mode_invalid"))
    if task_type == "single_label" and threshold.get("mode") == "validation_global":
        errors.append(_t("data_validate_evaluation_configuration_validation_global_threshold_only_applies_multi_label"))
    try:
        if not 0.0 <= float(threshold.get("value", 0.5)) <= 1.0:
            errors.append(_t("data_validate_evaluation_configuration_evaluation_threshold_value_must_located_at_0"))
        if float(threshold.get("grid_step", 0.01)) <= 0:
            errors.append(_t("data_validate_evaluation_configuration_evaluation_threshold_grid_step_must_positive_number"))
        if threshold.get("mode") == "validation_global":
            start = float(threshold.get("grid_start", 0.0))
            end = float(threshold.get("grid_end", 1.0))
            step = float(threshold.get("grid_step", 0.01))
            if not 0.0 <= start < end <= 1.0:
                errors.append(_t("config_validate_threshold_grid_threshold_search_range_must_satisfy_0_grid"))
            if step > end - start:
                errors.append(_t("data_validate_evaluation_configuration_evaluation_threshold_grid_step_cannot_greater_than"))
    except (TypeError, ValueError):
        errors.append(_t("data_validate_evaluation_configuration_invalid_evaluation_threshold_numeric_value"))
    return errors



# ==========================
# Atomic result persistence
#
# Convert tensors and nested values to serializable forms, then replace target
# files atomically to avoid partially written configuration or metric output.
# ==========================
def json_safe(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return json_safe(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def atomic_write_bytes(path: str | os.PathLike[str], payload: bytes) -> None:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def atomic_json(path: str | os.PathLike[str], payload: Any) -> None:
    raw = (
        json.dumps(json_safe(payload), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")
    atomic_write_bytes(path, raw)


def atomic_torch_save(path: str | os.PathLike[str], payload: Any) -> None:
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        with open(tmp_name, "rb+") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


# ==========================
# Prediction/result structures and base metric primitives
#
# Hold one split's predictions and compute stable confusion, ranking, and
# averaging operations shared by single-label and multi-label metrics.
# ==========================
class EvaluationError(ValueError):
    """Raised when predictions or metric settings violate requirements."""

    pass


@dataclasses.dataclass
class PredictionBundle:
    """Hold aligned predictions and metadata for one dataset split.

    Attributes
    ----------
    split : str
        Logical split name.
    target : Tensor or None
        Ground-truth labels when available.
    logits, probability : Tensor
        Raw model outputs and task-appropriate probability conversion.
    sample_ids : list
        Identifiers aligned with rows in the prediction tensors.
    label_names : tuple of str
        Classes in output-column order.
    extras : list or None
        Optional model-specific evidence captured during forward passes.
    """

    split: str
    target: torch.Tensor | None
    logits: torch.Tensor
    probability: torch.Tensor
    sample_ids: list[Any]
    label_names: tuple[str, ...]
    extras: list[Any] | None = None


@dataclasses.dataclass
class EvaluationResult:
    """Combine split loss, calculated metrics, and per-sample predictions.

    Attributes
    ----------
    split : str
        Evaluated split name.
    loss : float
        Mean criterion loss, or NaN when labels are unavailable.
    metrics : dict
        Selected aggregate and per-class metric results.
    predictions : PredictionBundle
        Complete aligned outputs used to derive the metrics.
    """

    split: str
    loss: float
    metrics: dict[str, Any]
    predictions: PredictionBundle


def _finite_mean(values: Iterable[float]) -> float:
    valid = [float(v) for v in values if math.isfinite(float(v))]
    return math.nan if not valid else statistics.fmean(valid)


def _safe_div(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    """Divide tensors while defining a genuine zero denominator as zero.

    Count denominators happen to be integers, but this helper is also used for
    F1 where ``precision + recall`` is commonly between zero and one.  Clamping
    that denominator to one would silently under-report F1.
    """

    return torch.where(
        denominator != 0, numerator / denominator, torch.zeros_like(numerator)
    )


def binary_ranking_metrics(
    target: torch.Tensor, score: torch.Tensor
) -> tuple[float, float]:
    truth = target.to(torch.bool).flatten().cpu()
    values = score.to(torch.float64).flatten().cpu()
    positive = int(truth.sum())
    negative = int(truth.numel() - positive)
    if positive == 0:
        return math.nan, math.nan
    order = torch.argsort(values, descending=True, stable=True)
    sorted_truth = truth[order]
    sorted_score = values[order]
    distinct = torch.ones(sorted_score.numel(), dtype=torch.bool)
    if sorted_score.numel() > 1:
        distinct[:-1] = sorted_score[:-1] != sorted_score[1:]
    ends = torch.nonzero(distinct, as_tuple=False).flatten()
    tp = torch.cumsum(sorted_truth.to(torch.float64), 0)[ends]
    fp = torch.cumsum((~sorted_truth).to(torch.float64), 0)[ends]
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tp / float(positive)
    previous = torch.cat([torch.zeros(1, dtype=torch.float64), recall[:-1]])
    ap = float(torch.sum((recall - previous) * precision))
    if negative == 0:
        return math.nan, ap
    tpr = torch.cat([torch.zeros(1, dtype=torch.float64), tp / float(positive)])
    fpr = torch.cat([torch.zeros(1, dtype=torch.float64), fp / float(negative)])
    auc = float(torch.trapz(tpr, fpr))
    return auc, ap


def confusion_matrix(
    target: torch.Tensor, prediction: torch.Tensor, count: int
) -> torch.Tensor:
    truth = target.to(torch.long).flatten()
    pred = prediction.to(torch.long).flatten()
    valid = (truth >= 0) & (truth < count) & (pred >= 0) & (pred < count)
    encoded = truth[valid] * count + pred[valid]
    return (
        torch.bincount(encoded, minlength=count * count)
        .reshape(count, count)
        .to(torch.float64)
    )


def mcc_from_confusion(cm: torch.Tensor) -> float:
    total = cm.sum()
    true_sum = cm.sum(1)
    pred_sum = cm.sum(0)
    correct = torch.diag(cm).sum()
    cov_ytyp = correct * total - torch.dot(true_sum, pred_sum)
    cov_ypyp = total.square() - torch.dot(pred_sum, pred_sum)
    cov_ytyt = total.square() - torch.dot(true_sum, true_sum)
    denom = (cov_ypyp * cov_ytyt).clamp_min(0).sqrt()
    return 0.0 if float(denom) == 0.0 else float(cov_ytyp / denom)


def single_label_metrics(
    target: torch.Tensor,
    probability: torch.Tensor,
    label_names: Sequence[str],
    selected: Sequence[str],
) -> dict[str, Any]:
    truth = target.to(torch.long).flatten()
    prediction = probability.argmax(1)
    count = probability.shape[1]
    cm = confusion_matrix(truth, prediction, count)
    tp = torch.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    support = cm.sum(1)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    total = float(cm.sum())
    accuracy = float(tp.sum() / max(total, 1.0))
    weighted_f1 = float((f1 * support).sum() / support.sum().clamp_min(1.0))
    aucs, aps = [], []
    need_rank = any(
        key in selected
        for key in ("macro_auc", "micro_auc", "macro_ap", "micro_ap", "per_class")
    )
    if need_rank:
        for class_id in range(count):
            auc, ap = binary_ranking_metrics(
                truth == class_id, probability[:, class_id]
            )
            aucs.append(auc)
            aps.append(ap)
    result: dict[str, Any] = {}
    available = {
        "accuracy": accuracy,
        "balanced_accuracy": float(recall.mean()),
        "mcc": mcc_from_confusion(cm),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_precision": float(
            (precision * support).sum() / support.sum().clamp_min(1.0)
        ),
        "weighted_recall": float(
            (recall * support).sum() / support.sum().clamp_min(1.0)
        ),
        "weighted_f1": weighted_f1,
        "macro_auc": _finite_mean(aucs) if aucs else math.nan,
        "macro_ap": _finite_mean(aps) if aps else math.nan,
    }
    for key in selected:
        if key in available:
            result[key] = available[key]
    if "micro_auc" in selected or "micro_ap" in selected:
        one_hot = torch.nn.functional.one_hot(truth, num_classes=count).to(torch.bool)
        micro_auc, micro_ap = binary_ranking_metrics(one_hot, probability)
        if "micro_auc" in selected:
            result["micro_auc"] = micro_auc
        if "micro_ap" in selected:
            result["micro_ap"] = micro_ap
    if "confusion_matrix" in selected:
        result["confusion_matrix"] = cm.to(torch.long).tolist()
    if "per_class" in selected:
        result["per_class"] = [
            {
                "class_id": i,
                "label": label_names[i] if i < len(label_names) else str(i),
                "support": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "auc": aucs[i] if aucs else math.nan,
                "ap": aps[i] if aps else math.nan,
            }
            for i in range(count)
        ]
    result["valid_auc_class_count"] = sum(math.isfinite(v) for v in aucs)
    result["valid_ap_class_count"] = sum(math.isfinite(v) for v in aps)
    return result


# ==========================
# Multi-label threshold, Fmax, and per-class metrics
#
# Calculate fixed-threshold label decisions and official sample-centric Fmax
# while preserving Validation-only threshold selection semantics.
# ==========================
def sample_centric_f_at_threshold(
    target: torch.Tensor,
    probability: torch.Tensor,
    threshold: float,
    *,
    greater_equal: bool = True,
) -> dict[str, float]:
    truth = target.to(torch.bool)
    if bool(torch.any(truth.sum(1) == 0)):
        raise EvaluationError(_t("data_sample_centric_f_at_threshold_sample_has_zero_positive_labels_current_official"))
    prediction = probability >= threshold if greater_equal else probability > threshold
    tp = (prediction & truth).sum(1).to(torch.float64)
    pred_count = prediction.sum(1).to(torch.float64)
    true_count = truth.sum(1).to(torch.float64)
    has_prediction = pred_count > 0
    sample_precision = tp / pred_count.clamp_min(1.0)
    precision = float(
        (sample_precision * has_prediction).sum() / has_prediction.sum().clamp_min(1)
    )
    recall = float((tp / true_count).mean())
    f_score = (
        0.0
        if precision + recall <= 0
        else 2.0 * precision * recall / (precision + recall)
    )
    return {"f": f_score, "precision": precision, "recall": recall}


def fmax_sweep(
    target: torch.Tensor,
    probability: torch.Tensor,
    start: float = 0.0,
    end: float = 1.0,
    step: float = 0.01,
    *,
    greater_equal: bool = False,
) -> dict[str, Any]:
    """Search sample-centric F, keeping strict comparison for reported Fmax."""
    if bool(torch.any(target.sum(1) == 0)):
        return {
            "fmax": math.nan,
            "threshold": math.nan,
            "precision": math.nan,
            "recall": math.nan,
            "available": False,
            "reason": "zero-positive-label sample",
        }
    count = int(round((end - start) / step))
    thresholds = [start + i * step for i in range(count + 1)]
    rows = []
    for threshold in thresholds:
        metric = sample_centric_f_at_threshold(
            target, probability, threshold, greater_equal=greater_equal
        )
        rows.append((threshold, metric))
    maximum = max(row[1]["f"] for row in rows)
    tied = [row for row in rows if abs(row[1]["f"] - maximum) <= 1e-12]
    chosen = min(tied, key=lambda row: (abs(row[0] - 0.5), -row[0]))
    return {
        "fmax": maximum,
        "threshold": float(chosen[0]),
        "precision": chosen[1]["precision"],
        "recall": chosen[1]["recall"],
        "available": True,
        "tied_thresholds": [float(row[0]) for row in tied],
    }


def multilabel_metrics(
    target: torch.Tensor,
    probability: torch.Tensor,
    threshold: float,
    label_names: Sequence[str],
    selected: Sequence[str],
    threshold_grid: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    truth = target.to(torch.bool)
    prediction = probability >= float(threshold)
    tp = (prediction & truth).sum(0).to(torch.float64)
    fp = (prediction & ~truth).sum(0).to(torch.float64)
    fn = (~prediction & truth).sum(0).to(torch.float64)
    tn = (~prediction & ~truth).sum(0).to(torch.float64)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    support = tp + fn
    total_tp, total_fp, total_fn = float(tp.sum()), float(fp.sum()), float(fn.sum())
    micro_precision = total_tp / max(total_tp + total_fp, 1.0)
    micro_recall = total_tp / max(total_tp + total_fn, 1.0)
    micro_f1 = (
        0.0
        if micro_precision + micro_recall == 0
        else 2 * micro_precision * micro_recall / (micro_precision + micro_recall)
    )
    aucs, aps = [], []
    need_rank = any(
        key in selected
        for key in ("macro_auc", "micro_auc", "macro_ap", "micro_ap", "per_class")
    )
    if need_rank:
        for class_id in range(target.shape[1]):
            auc, ap = binary_ranking_metrics(
                truth[:, class_id], probability[:, class_id]
            )
            aucs.append(auc)
            aps.append(ap)
    available: dict[str, Any] = {
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "weighted_f1": float((f1 * support).sum() / support.sum().clamp_min(1.0)),
        "label_wise_accuracy": float(
            ((tp + tn) / (tp + tn + fp + fn).clamp_min(1.0)).mean()
        ),
        "subset_accuracy": float(
            torch.all(prediction == truth, 1).to(torch.float64).mean()
        ),
        "hamming_loss": float((prediction != truth).to(torch.float64).mean()),
        "macro_auc": _finite_mean(aucs) if aucs else math.nan,
        "macro_ap": _finite_mean(aps) if aps else math.nan,
    }
    if "micro_auc" in selected or "micro_ap" in selected:
        auc, ap = binary_ranking_metrics(truth.reshape(-1), probability.reshape(-1))
        available["micro_auc"], available["micro_ap"] = auc, ap
    result = {key: available[key] for key in selected if key in available}
    if "fmax" in selected:
        grid = threshold_grid or {}
        sweep = fmax_sweep(
            target,
            probability,
            float(grid.get("grid_start", 0.0)),
            float(grid.get("grid_end", 1.0)),
            float(grid.get("grid_step", 0.01)),
        )
        result["fmax"] = sweep["fmax"]
        result["fmax_details"] = sweep
    if "per_class" in selected:
        result["per_class"] = [
            {
                "class_id": i,
                "label": label_names[i] if i < len(label_names) else str(i),
                "support": int(support[i]),
                "accuracy": float(
                    (tp[i] + tn[i]) / (tp[i] + tn[i] + fp[i] + fn[i]).clamp_min(1.0)
                ),
                "auc": aucs[i] if aucs else math.nan,
                "ap": aps[i] if aps else math.nan,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i in range(target.shape[1])
        ]
    if "score_scale" in selected:
        count = prediction.sum(1)
        result["score_scale"] = {
            "mean_true_labels_per_sample": float(
                target.sum(1).to(torch.float64).mean()
            ),
            "mean_predicted_labels_per_sample": float(count.to(torch.float64).mean()),
            "zero_label_fraction": float((count == 0).to(torch.float64).mean()),
            "one_label_fraction": float((count == 1).to(torch.float64).mean()),
            "two_label_fraction": float((count == 2).to(torch.float64).mean()),
            "ge_three_label_fraction": float((count >= 3).to(torch.float64).mean()),
        }
    result["threshold"] = float(threshold)
    result["valid_auc_class_count"] = sum(math.isfinite(v) for v in aucs)
    result["valid_ap_class_count"] = sum(math.isfinite(v) for v in aps)
    return result


# ==========================
# Guided command and split-summary output
#
# Format shell-safe commands for guided workflows, then write
# concise numeric CSV rows for final Validation and optional Test results.
# ==========================
def _nested_config_value(config: Mapping[str, Any], path: str) -> Any:
    value: Any = config
    for segment in path.split("."):
        if not isinstance(value, Mapping) or segment not in value:
            return None
        value = value[segment]
    return value


def _command_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _shell_argument(value: str) -> str:
    """Quote one command argument for the shell used by the current host.

    PowerShell does not treat backslash as a quote escape, so JSON-bearing
    ``--set`` values must be enclosed by single quotes on Windows. POSIX
    platforms use :func:`shlex.quote` for the corresponding shell contract.
    """
    text = str(value)
    if os.name == "nt":
        return "'" + text.replace("'", "''") + "'"
    return shlex.quote(text)


from common.cli_help import relative_path, display_path


def _format_cli_command(
    entry_script: str | os.PathLike[str], arguments: Sequence[str]
) -> str:
    tokens = ["python", _shell_argument(relative_path(entry_script))]
    for argument in arguments:
        text = str(display_path(argument))
        tokens.append(text if text.startswith("--") else _shell_argument(text))
    return " ".join(tokens)


def _print_cli_command(command: str) -> None:
    print(_t("data_preview_ready_run_commands"))
    print(command)
    print()
