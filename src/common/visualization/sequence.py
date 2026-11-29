#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evidence visualization for sequence and image models.

Responsibilities
----------------
- Select samples and align class evidence with the original input.
- Render figures and replay checkpoints or assemble optional videos.
"""

from __future__ import annotations

from common.cli_help import t as _project_message

from common.cli_help import t as _t, format_exception
import contextlib
import csv
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.data_evaluation import collate_canonical, atomic_json


STYLE_TEMPLATES: dict[str, dict[str, Any]] = {
    "paper_compact": {
        "figure": {"figsize": [14.0, 5.2], "dpi": 220, "facecolor": "white"},
        "layout": {"left": 0.055, "right": 0.94, "bottom": 0.13, "top": 0.72, "wspace": 0.34},
        "header": {"fontsize": 13, "fontweight": "normal", "align": "center"},
        "subplot": {"fontsize": 11, "fontweight": "normal"},
        "axes": {"label_fontsize": 9, "tick_fontsize": 8},
        "colorbar": {"label_fontsize": 9, "tick_fontsize": 8},
        "colormap": {"input": "gray", "evidence": "coolwarm", "overlay": "coolwarm", "delta": "coolwarm"},
    },
    "paper_balanced": {
        "figure": {"figsize": [17.0, 6.3], "dpi": 220, "facecolor": "white"},
        "layout": {"left": 0.05, "right": 0.94, "bottom": 0.12, "top": 0.71, "wspace": 0.38},
        "header": {"fontsize": 16, "fontweight": "normal", "align": "center"},
        "subplot": {"fontsize": 14, "fontweight": "normal"},
        "axes": {"label_fontsize": 11, "tick_fontsize": 10},
        "colorbar": {"label_fontsize": 11, "tick_fontsize": 10},
        "colormap": {"input": "gray", "evidence": "coolwarm", "overlay": "coolwarm", "delta": "coolwarm"},
    },
    "presentation_wide": {
        "figure": {"figsize": [21.0, 7.5], "dpi": 180, "facecolor": "white"},
        "layout": {"left": 0.045, "right": 0.945, "bottom": 0.12, "top": 0.70, "wspace": 0.42},
        "header": {"fontsize": 21, "fontweight": "semibold", "align": "center"},
        "subplot": {"fontsize": 18, "fontweight": "semibold"},
        "axes": {"label_fontsize": 14, "tick_fontsize": 12},
        "colorbar": {"label_fontsize": 13, "tick_fontsize": 12},
        "colormap": {"input": "gray", "evidence": "coolwarm", "overlay": "coolwarm", "delta": "coolwarm"},
    },
    "debug_dense": {
        "figure": {"figsize": [18.5, 7.0], "dpi": 180, "facecolor": "white"},
        "layout": {"left": 0.05, "right": 0.94, "bottom": 0.13, "top": 0.70, "wspace": 0.45},
        "header": {"fontsize": 15, "fontweight": "bold", "align": "left"},
        "subplot": {"fontsize": 13, "fontweight": "bold"},
        "axes": {"label_fontsize": 11, "tick_fontsize": 10},
        "colorbar": {"label_fontsize": 11, "tick_fontsize": 10},
        "colormap": {"input": "gray", "evidence": "RdBu_r", "overlay": "RdBu_r", "delta": "RdBu_r"},
    },
}


def _plt():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    return plt


def _safe(value: Any, n: int = 120) -> str:
    text = re.sub(r"[^A-Za-z0-9_.=-]+", "_", str(value)).strip("_")
    return (text or "unnamed")[:n]


def _cpu(value: torch.Tensor | None) -> torch.Tensor | None:
    return None if value is None else value.detach().float().cpu()


def _state_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _autocast(device: torch.device, enabled: bool | torch.dtype):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=enabled if isinstance(enabled, torch.dtype) else torch.float16)
    return contextlib.nullcontext()


def _normalize_image(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr)
    vals = arr[finite]
    lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo + 1e-12:
        out = np.zeros_like(arr)
        out[finite] = 0.5
        return out
    out = (arr - lo) / (hi - lo)
    out[~finite] = 0
    return np.clip(out, 0, 1)


def _image_display(sample_chw: torch.Tensor) -> tuple[np.ndarray, str | None]:
    sample = _cpu(sample_chw)
    if sample is None or sample.ndim != 3:
        raise ValueError(_t('runtime_visualization_runtime_119'))
    a = sample.numpy()
    if a.shape[0] == 1:
        return _normalize_image(a[0]), "gray"
    if a.shape[0] >= 3:
        return _normalize_image(np.transpose(a[:3], (1, 2, 0))), None
    return _normalize_image(a.mean(axis=0)), "gray"


def _reduce_evidence(evidence: torch.Tensor, mask: torch.Tensor | None, reduce: str) -> torch.Tensor:
    key = str(reduce).lower().strip()
    if mask is None:
        masked = evidence
    else:
        mask = mask.to(device=evidence.device, dtype=torch.bool)
        masked = evidence * mask.unsqueeze(-1).to(evidence.dtype)
    if key == "sum":
        return masked.sum(dim=1)
    if key == "max":
        if mask is None:
            return evidence.max(dim=1).values
        value = evidence.masked_fill(~mask.unsqueeze(-1), -torch.finfo(evidence.dtype).max).max(dim=1).values
        value[mask.sum(dim=1) == 0] = 0
        return value
    if mask is None:
        return evidence.mean(dim=1)
    return masked.sum(dim=1) / mask.sum(dim=1).clamp_min(1).to(evidence.dtype).unsqueeze(-1)


def _heads(backbone: nn.Module, count: int) -> list[nn.Module]:
    head = backbone.LMHead
    if isinstance(head, (nn.ModuleList, list, tuple)):
        return list(head)[:count]
    return [head for _ in range(count)]


def _hierarchical_details(model: nn.Module, x: torch.Tensor, mask: torch.Tensor | None = None):
    """Recreate V14 local evidence/details without replacing project forward semantics."""
    backbone = model
    # Preserve the project model's exact prediction path. Details below are
    # collected separately and never replace/reduce the logits.
    logits = backbone(x, mask=mask) if mask is not None else backbone(x)
    checked = backbone._checkInput(x, mask)
    made = backbone._makeScales(x, checked)
    if len(made) == 3:
        features, masks, shapes = made
    else:
        features, masks = made
        shapes = []
        if getattr(backbone, "inputFormat", "") == "BCHW":
            for fea in features:
                L = int(fea.size(1))
                side = int(round(math.sqrt(L)))
                shapes.append((side, L // max(1, side)) if side and L % side == 0 else (L,))
        else:
            shapes = [(int(fea.size(1)),) for fea in features]
    heads = _heads(backbone, len(features))
    local, dist, response, scale = [], [], [], []
    for head, fea, m in zip(heads, features, masks):
        out, extra = head(fea, mask=m, returnPool=True, returnReassign=True, returnDetails=True, detachDetails=True)
        local.append(extra["reassign"].detach())
        dist.append(extra["dist"].detach())
        response.append(extra["response"].detach())
        scale.append(out.unsqueeze(1))
    scale_ev = torch.cat(scale, dim=1)
    return logits, {
        "featureList": [v.detach() for v in features],
        "maskList": masks,
        "shapeList": [tuple(int(z) for z in s) for s in shapes],
        "localEvidenceList": local,
        "distList": dist,
        "responseList": response,
        "scaleEvidence": scale_ev.detach(),
    }


def _forward_details(model: nn.Module, x: torch.Tensor, mask: torch.Tensor | None = None):
    from common.training.runtime import ExternalLiftAttentionWrapper
    if isinstance(model, ExternalLiftAttentionWrapper):
        encoded = model.scalar_encoder(x)
        return (*_hierarchical_details(model.attention_model, encoded, mask), x)
    name = model.__class__.__name__
    if name in {"HierarchicalCNNLandMarkClassifier", "HierarchicalAttentionLandMarkClassifier"}:
        return (*_hierarchical_details(model, x, mask), x)
    kwargs = {"returnPool": True, "returnReassign": True, "returnDetails": True, "detachDetails": True}
    if mask is not None:
        kwargs["mask"] = mask
    logits, extra = model(x, **kwargs)
    return logits, extra, x


def _class_name(bundle, index: int) -> str:
    names = tuple(bundle.label_spec.label_names or ())
    return names[index] if 0 <= index < len(names) else f"Class {index}"


def _figure_class_name(bundle, index: int) -> str:
    name = str(_class_name(bundle, index))
    return name if name.strip() and name.isascii() else f"Class {index}"


def _target_class(cfg: Mapping[str, Any], logits: torch.Tensor, true_label: int, best_pred: int | None) -> int:
    mode = str(cfg.get("target_mode", "best_pred"))
    if mode == "true":
        return int(true_label)
    if mode == "fixed":
        return int(cfg.get("target_class", 0))
    if mode == "best_pred" and best_pred is not None:
        return int(best_pred)
    return int(logits.float().argmax(dim=1)[0])


def _competitor(logits: Sequence[float], target: int) -> int | None:
    candidates = [i for i in range(len(logits)) if i != target]
    return max(candidates, key=lambda i: logits[i]) if candidates else None


def _fixed_range(arr: np.ndarray) -> tuple[float, float]:
    values = np.asarray(arr, dtype=np.float32)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return -1.0, 1.0
    scale = max(float(np.quantile(np.abs(values), 0.995)), 1e-6)
    return -scale, scale


def _style(cfg: Mapping[str, Any]) -> dict[str, Any]:
    if cfg.get("style"):
        from common.training.settings import validate_visual_style
        validate_visual_style(cfg["style"])
    base = STYLE_TEMPLATES.get(str(cfg.get("style_template", "paper_balanced")), STYLE_TEMPLATES["paper_balanced"])
    result = json.loads(json.dumps(base))
    if cfg.get("render_dpi") is not None:
        result["figure"]["dpi"] = int(cfg["render_dpi"])
    for group, values in (cfg.get("style") or {}).items():
        if isinstance(values, Mapping):
            result.setdefault(group, {}).update({key: value for key, value in values.items() if value is not None})
    return result


def _style_overrides(cfg: Mapping[str, Any], group: str) -> dict[str, Any]:
    return {key: value for key, value in (cfg.get("style") or {}).get(group, {}).items() if value is not None}


def _apply_plot_style(fig, axes, bars, cfg: Mapping[str, Any], *, alpha=None, heatmap=False) -> None:
    """Apply labels and typography without changing data or evidence artists."""
    figure = _style_overrides(cfg, "figure")
    if "facecolor" in figure:
        fig.set_facecolor(figure["facecolor"])
    if "figsize" in figure and not cfg.get("auto_layout", True):
        fig.set_size_inches(*figure["figsize"], forward=True)
    labels = _style_overrides(cfg, "labels")
    subplot = _style_overrides(cfg, "subplot")
    axis_style = _style_overrides(cfg, "axes")
    bar_style = _style_overrides(cfg, "colorbar")
    roles = ["evidence"] if heatmap else ["input", "evidence", "overlay", "delta"]
    for index, ax in enumerate(axes):
        role = roles[min(index, len(roles) - 1)]
        title = labels.get(role + "_title")
        if title is not None:
            if role == "overlay" and alpha is not None:
                title = str(title).replace("{alpha}", f"{float(alpha):.2f}")
            ax.set_title(title)
        for key, value in subplot.items():
            if key in {"fontsize", "fontweight", "color"}:
                ax.title.set(**{key: value})
        for direction in ("x", "y"):
            value = labels.get(role + "_" + direction + "_label", labels.get(direction + "_label"))
            if value is not None:
                getattr(ax, "set_" + direction + "label")(value)
            artist = getattr(ax, direction + "axis").label
            for source, target in (("label_fontsize", "fontsize"), ("label_fontweight", "fontweight"), ("label_color", "color")):
                if source in axis_style:
                    artist.set(**{target: axis_style[source]})
        if "tick_fontsize" in axis_style:
            ax.tick_params(labelsize=axis_style["tick_fontsize"])
        if "tick_color" in axis_style:
            ax.tick_params(labelcolor=axis_style["tick_color"])
    for index, bar in bars:
        role = roles[min(index, len(roles) - 1)]
        label = labels.get(role + "_colorbar")
        if label is not None:
            bar.set_label(label)
        for source, target in (("label_fontsize", "fontsize"), ("label_fontweight", "fontweight"), ("label_color", "color")):
            if source in bar_style:
                bar.ax.yaxis.label.set(**{target: bar_style[source]})
        if "tick_fontsize" in bar_style:
            bar.ax.tick_params(labelsize=bar_style["tick_fontsize"])
        if "tick_color" in bar_style:
            bar.ax.tick_params(labelcolor=bar_style["tick_color"])


def _header_style(cfg: Mapping[str, Any], *, position=False) -> dict[str, Any]:
    header = _style_overrides(cfg, "header")
    settings = {key: value for key, value in header.items() if key == "color"}
    if position and "align" in header:
        settings["x"] = .05 if header["align"] == "left" else .95 if header["align"] == "right" else .5
    return settings


def _fixed_caption(fig, cfg: Mapping[str, Any]) -> None:
    caption = _style_overrides(cfg, "caption")
    if caption.get("text"):
        settings = {key: value for key, value in caption.items() if key in {"fontsize", "fontweight", "color"}}
        settings.setdefault("fontsize", 12)
        fig.text(.5, .77, caption["text"], ha="center", va="top", **settings)


def save_landmark_heatmap(score_blm: torch.Tensor, path: Path, score_name: str, topk: int, max_landmarks: int, max_tokens: int, dpi: int = 220, *, cfg: Mapping[str, Any] | None = None) -> list[str]:
    score = _cpu(score_blm)
    if score is None or score.ndim != 3 or score.size(0) != 1:
        return []
    matrix = score[0].transpose(0, 1)
    matrix = matrix[:min(int(matrix.size(0)), max(1, int(max_landmarks)))]
    token_count = int(matrix.size(1))
    path.parent.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    shown = matrix.numpy()
    columns = list(range(token_count))
    if token_count > int(max_tokens):
        union: set[int] = set()
        k = min(max(1, int(topk)), token_count)
        for row in shown:
            union.update(int(v) for v in np.argpartition(row, -k)[-k:])
        columns = sorted(union)
        shown = shown[:, columns]
    fig, ax = plt.subplots(figsize=(min(30, max(9, .28 * shown.shape[1] + 5)), min(22, max(5, .34 * shown.shape[0] + 3))))
    palette = _style_overrides(cfg or {}, "colormap").get("evidence")
    im = ax.imshow(shown, aspect="auto", interpolation="nearest", **({"cmap": palette} if palette is not None else {}))
    ax.set_title(f"Landmark-Token {score_name}")
    ax.set_xlabel("Token")
    ax.set_ylabel("Landmark")
    ax.set_yticks(np.arange(shown.shape[0]))
    ax.set_yticklabels([f"LM{i}" for i in range(shown.shape[0])])
    if shown.shape[1] <= 60:
        pos = np.arange(shown.shape[1])
    else:
        pos = np.arange(0, shown.shape[1], max(1, shown.shape[1] // 30))
    ax.set_xticks(pos)
    tick_labels = [f"T{columns[int(i)]}" for i in pos]
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
    bar = fig.colorbar(im, ax=ax, fraction=.025, pad=.02)
    _apply_plot_style(fig, [ax], [(0, bar)], cfg or {}, heatmap=True)
    if (cfg or {}).get("auto_layout", True):
        from common.visualization.layout import adaptive_figure
        fig.set_dpi(int(dpi))
        # The full token count is stable across epochs even when the selected
        # Top-K union changes, so it is a reproducible display-size budget.
        panel_width = min(20.0, max(4.0, .13 * token_count + 1.5))
        panel_height = min(22.0, max(2.0, .22 * shown.shape[0] + .5))
        ax.set_xticklabels([f"T{max(0, token_count - 1)}"] * len(pos), rotation=90, fontsize=7)
        adaptive_figure(fig, [ax], cfg or {}, path, "heatmap",
                        (panel_width, panel_height), colorbars=[(0, bar)])
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=7)
        ticks = _style_overrides(cfg or {}, "axes")
        if "tick_fontsize" in ticks:
            ax.tick_params(labelsize=ticks["tick_fontsize"])
        if "tick_color" in ticks:
            ax.tick_params(labelcolor=ticks["tick_color"])
        fig.savefig(path, dpi=dpi, bbox_inches=None)
    else:
        fig.tight_layout()
        margins = {key: value for key, value in _style_overrides(cfg or {}, "layout").items() if key in {"left", "right", "bottom", "top", "wspace"}}
        if margins:
            fig.subplots_adjust(**margins)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    return [str(path)]


def _spatial_reference_header(fig, title: str, path: Path, cfg: Mapping[str, Any], style: Mapping[str, Any]) -> None:
    """Fit complete metadata above a fixed spatial canvas without resizing its axes."""
    lines = title.splitlines()
    detail = lines.pop() if lines and lines[-1].startswith("cnn ") else ""
    rows = []
    for line in lines:
        line = re.sub(r"^epoch_(\d+)", lambda match: f"Epoch {int(match.group(1))}", line)
        line = re.sub(r"^best(?=\s|$)", "Best model", line)
        fields = line.split(" | ")
        count = 4 if fields and fields[0].startswith("Logit C") else len(fields)
        for start in range(0, len(fields), max(1, count)):
            rows.append("   ".join(fields[start:start + max(1, count)]))

    header = style["header"]
    dpi = fig.dpi
    available_height = .19 * fig.bbox.height
    fontsize = (float(header["fontsize"]) if "fontsize" in _style_overrides(cfg, "header") else
                min(float(header["fontsize"]), available_height * 72 / (dpi * 1.18 * max(1, len(rows)))))
    from matplotlib.font_manager import FontProperties
    renderer = fig.canvas.get_renderer()
    font = FontProperties(size=fontsize, weight=header["fontweight"])
    widest = max((renderer.get_text_width_height_descent(row, font, False)[0] for row in rows), default=1)
    if "fontsize" not in _style_overrides(cfg, "header"):
        fontsize *= min(1.0, .95 * fig.bbox.width / max(1, widest))
    step = fontsize * dpi / 72 * 1.18 / fig.bbox.height
    align = _style_overrides(cfg, "header").get("align", "center")
    header_x = .05 if align == "left" else .95 if align == "right" else .5
    for index, row in enumerate(rows):
        fig.text(header_x, .98 - index * step, row, ha=align, va="top",
                 fontsize=fontsize, fontweight=header["fontweight"], **_header_style(cfg))

    name = path.stem
    direction = "median" if str(cfg.get("roi_direction_reduce", "mean")) == "median" else "mean"
    strength = str(cfg.get("roi_strength_reduce", "geomean"))
    strength = strength if strength in {"min", "mean"} else "geomean"
    agreement = "" if str(cfg.get("roi_agreement", "continuous")) == "none" else " × continuous agreement"
    if name == "global_target_margin_consensus_roi_overlay":
        detail = (f"Multi-layer CONSENSUS ROI: sign=normalized {direction} direction, "
                  f"strength={strength}(abs(N)){agreement}")
    elif name == "global_target_margin_consensus_roi_mask_overlay":
        detail = "Multi-layer CONSENSUS ROI mask"
    elif name == "global_target_margin_norm_mean_overlay":
        detail = f"Multi-layer normalized {direction} direction"
    elif detail:
        detail = "CNN " + detail.removeprefix("cnn ")
    caption = _style_overrides(cfg, "caption")
    detail = caption.get("text", detail)
    if detail:
        caption_size = float(caption.get("fontsize", min(12.0, float(header["fontsize"]))))
        font = FontProperties(size=caption_size, **({"weight": caption["fontweight"]} if "fontweight" in caption else {}))
        width = renderer.get_text_width_height_descent(detail, font, False)[0]
        if "fontsize" not in caption:
            caption_size *= min(1.0, .95 * fig.bbox.width / max(1, width))
        extra = {key: value for key, value in caption.items() if key in {"fontweight", "color"}}
        fig.text(.5, .77, detail, ha="center", va="top", fontsize=caption_size, **extra)


def _adaptive_spatial_header(title: str, path: Path, cfg: Mapping[str, Any], reference_layout: bool):
    """Preserve the existing CNN captions in the automatic header band."""
    if not reference_layout:
        return title, ""
    lines = title.splitlines()
    detail = lines.pop() if lines and lines[-1].startswith("cnn ") else ""
    direction = "median" if str(cfg.get("roi_direction_reduce", "mean")) == "median" else "mean"
    strength = str(cfg.get("roi_strength_reduce", "geomean"))
    strength = strength if strength in {"min", "mean"} else "geomean"
    agreement = "" if str(cfg.get("roi_agreement", "continuous")) == "none" else " × continuous agreement"
    if path.stem == "global_target_margin_consensus_roi_overlay":
        detail = (f"Multi-layer CONSENSUS ROI: sign=normalized {direction} direction, "
                  f"strength={strength}(abs(N)){agreement}")
    elif path.stem == "global_target_margin_consensus_roi_mask_overlay":
        detail = "Multi-layer CONSENSUS ROI mask"
    elif path.stem == "global_target_margin_norm_mean_overlay":
        detail = f"Multi-layer normalized {direction} direction"
    elif detail:
        detail = "CNN " + detail.removeprefix("cnn ")
    return "\n".join(lines), detail


def save_spatial_overlay(sample: torch.Tensor, evidence: torch.Tensor, path: Path, title: str, alpha: float, cfg: Mapping[str, Any], delta: torch.Tensor | None = None, *, reference_layout: bool = False) -> str:
    style = _style(cfg)
    image, image_cmap = _image_display(sample)
    image_cmap = _style_overrides(cfg, "colormap").get("input", image_cmap)
    raw = _cpu(evidence).numpy()
    vmin, vmax = _fixed_range(raw)
    scale = max(abs(vmin), abs(vmax), 1e-6)
    alpha_map = np.clip(np.abs(raw) / scale, 0, 1) * float(alpha)
    panels = 4 if bool(cfg.get("show_delta_panel", False)) and (delta is not None or (cfg.get("auto_layout", True) and cfg.get("_layout_delta_available", True))) else 3
    plt = _plt()
    fig_cfg = style["figure"]
    fig, axes = plt.subplots(1, panels, figsize=tuple(fig_cfg["figsize"]), facecolor=fig_cfg["facecolor"])
    if reference_layout:
        fig.set_dpi(int(fig_cfg["dpi"]))
    axes = np.asarray(axes).reshape(-1)
    bars = []
    inp = axes[0].imshow(image, cmap=image_cmap or style["colormap"]["input"])
    axes[0].set_title("Input" if reference_layout else "Input Image")
    input_bar = fig.colorbar(inp, ax=axes[0], fraction=.046, pad=.035)
    bars.append((0, input_bar))
    input_bar.set_label("Input intensity (normalized)" if reference_layout else "Input intensity")
    ev = axes[1].imshow(raw, vmin=-scale, vmax=scale, cmap=style["colormap"]["evidence"])
    axes[1].set_title("Signed class evidence" if reference_layout else "Target Evidence")
    evidence_bar = fig.colorbar(ev, ax=axes[1], fraction=.046, pad=.035)
    bars.append((1, evidence_bar))
    evidence_bar.set_label("Signed evidence value" if reference_layout else "Evidence score")
    axes[2].imshow(image, cmap=image_cmap or style["colormap"]["input"])
    ov = axes[2].imshow(raw, vmin=-scale, vmax=scale, cmap=style["colormap"]["overlay"], alpha=alpha_map)
    axes[2].set_title(f"Signed evidence on input H/W\n(alpha={float(alpha):.2f})" if reference_layout else "Evidence Overlay")
    overlay_bar = fig.colorbar(ov, ax=axes[2], fraction=.046, pad=.035)
    bars.append((2, overlay_bar))
    overlay_bar.set_label("Signed evidence value" if reference_layout else "Overlay evidence")
    for bar in (input_bar, evidence_bar, overlay_bar):
        bar.ax.yaxis.label.set_size(style["colorbar"]["label_fontsize"])
        bar.ax.tick_params(labelsize=style["colorbar"]["tick_fontsize"])
    if panels == 4:
        d = np.zeros_like(raw) if delta is None else _cpu(delta).numpy()
        di = axes[3].imshow(d, vmin=-scale, vmax=scale, cmap=style["colormap"]["delta"])
        axes[3].set_title("Change from first recorded frame")
        bars.append((3, fig.colorbar(di, ax=axes[3], fraction=.046, pad=.035)))
    for ax in axes:
        ax.set_xlabel("X (pixel)" if reference_layout else "X")
        ax.set_ylabel("Y (pixel)" if reference_layout else "Y")
        if reference_layout:
            from matplotlib.ticker import MaxNLocator
            ax.set_anchor("C")
            ax.set_title(ax.get_title(), fontsize=style["subplot"]["fontsize"], fontweight=style["subplot"]["fontweight"])
            ax.xaxis.label.set_size(style["axes"]["label_fontsize"])
            ax.yaxis.label.set_size(style["axes"]["label_fontsize"])
            ax.tick_params(labelsize=style["axes"]["tick_fontsize"])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 4, 5, 10]))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True, steps=[1, 2, 4, 5, 10]))
    _apply_plot_style(fig, axes, bars, cfg, alpha=alpha)
    header = style["header"]
    if cfg.get("auto_layout", True):
        from common.visualization.layout import adaptive_figure
        fig.set_dpi(int(fig_cfg["dpi"]))
        ratio = float(image.shape[1]) / max(1, int(image.shape[0]))
        side = max(3.0, min(4.5, float(fig_cfg["figsize"][0]) / panels * .66))
        panel_width, panel_height = side * math.sqrt(ratio), side / math.sqrt(ratio)
        factor = min(1.0, 6.0 / max(panel_width, panel_height))
        panel_width, panel_height = max(.5, panel_width * factor), max(.5, panel_height * factor)
        body, caption = _adaptive_spatial_header(title, path, cfg, reference_layout)
        adaptive_figure(fig, axes, cfg, path, "spatial", (panel_width, panel_height),
                        title=body, caption=caption, header_fontsize=float(header["fontsize"]),
                        header_weight=header["fontweight"],
                        caption_fontsize=min(12.0, float(header["fontsize"])), colorbars=bars)
    else:
        if reference_layout:
            _spatial_reference_header(fig, title, path, cfg, style)
        else:
            fig.suptitle(title, fontsize=header["fontsize"], fontweight=header["fontweight"], ha=header["align"], **_header_style(cfg, position=True))
            _fixed_caption(fig, cfg)
        fig.subplots_adjust(left=style["layout"]["left"], right=style["layout"]["right"], bottom=style["layout"]["bottom"], top=(style["layout"]["top"] if "top" in _style_overrides(cfg, "layout") else min(.637, style["layout"]["top"]) if reference_layout else style["layout"]["top"]), wspace=style["layout"]["wspace"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(fig_cfg["dpi"]), bbox_inches=None if reference_layout or cfg.get("auto_layout", True) else "tight", facecolor=fig_cfg["facecolor"])
    plt.close(fig)
    return str(path)


def _normalize_evidence_maps(maps: Sequence[torch.Tensor], cfg: Mapping[str, Any]):
    method = str(cfg.get("roi_normalization", "robust_maxabs"))
    q = float(cfg.get("roi_quantile", .95))
    eps = max(float(cfg.get("roi_eps", 1e-6)), 1e-12)
    out, scales = [], []
    for raw in maps:
        x = _cpu(raw)
        vals = x[torch.isfinite(x)]
        if vals.numel() == 0:
            scale = 1.0
        elif method == "maxabs":
            scale = float(vals.abs().max())
        elif method == "rms":
            scale = float(torch.sqrt(torch.mean(vals.square())))
        elif method == "none":
            scale = 1.0
        else:
            scale = float(torch.quantile(vals.abs(), q))
        scale = scale if math.isfinite(scale) and scale >= eps else 1.0
        n = x / scale
        if method != "none":
            n = n.clamp(-1, 1)
        out.append(n); scales.append(scale)
    return out, scales


def _fuse_roi(maps: Sequence[torch.Tensor], cfg: Mapping[str, Any]):
    norm, scales = _normalize_evidence_maps(maps, cfg)
    stack = torch.stack(norm, 0)
    eps = max(float(cfg.get("roi_eps", 1e-6)), 1e-12)
    direction = stack.median(0).values if str(cfg.get("roi_direction_reduce", "mean")) == "median" else stack.mean(0)
    abs_stack = stack.abs()
    strength_mode = str(cfg.get("roi_strength_reduce", "geomean"))
    if strength_mode == "min":
        strength = abs_stack.min(0).values
    elif strength_mode == "mean":
        strength = abs_stack.mean(0)
    else:
        strength = (torch.exp(torch.mean(torch.log(abs_stack.clamp_min(eps)), 0)) - eps).clamp_min(0)
    if str(cfg.get("roi_agreement", "continuous")) == "none":
        agreement = torch.ones_like(direction)
    else:
        mean_abs = abs_stack.mean(0)
        agreement = torch.where(mean_abs > eps, (direction.abs() / mean_abs.clamp_min(eps)).clamp(0, 1), torch.zeros_like(direction))
    roi_strength = (strength * agreement).clamp(0, 1)
    signed_roi = torch.sign(direction) * roi_strength
    percentile = float(cfg.get("roi_percentile", 80.0)) / 100.0
    threshold = max(float(cfg.get("roi_min_strength", .15)), float(torch.quantile(roi_strength.reshape(-1), percentile)))
    hard = signed_roi * (roi_strength >= threshold).to(signed_roi.dtype)
    return {"normalized": norm, "scales": scales, "direction": direction, "signed_roi": signed_roi, "hard": hard, "threshold": threshold}


def _project_grid(grid: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(_cpu(grid).view(1, 1, *grid.shape), size=hw, mode="bilinear", align_corners=False)[0, 0]


def _project_sequence(evidence: torch.Tensor, length: int,
                      scale_mask: torch.Tensor | None = None,
                      input_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Approximate alignment from a downsampled token scale to original samples.

    This is linear interpolation for *display*, not an exact inverse of a
    convolution or attention layer. Invalid/padded positions never contribute.
    """
    values = _cpu(evidence).flatten()
    if values.numel() == 0 or length <= 0:
        raise ValueError(_project_message('project_check_017'))
    if scale_mask is not None:
        valid = _cpu(scale_mask).flatten().bool()
        if valid.numel() != values.numel():
            raise ValueError(_project_message('project_check_021'))
        values = values.masked_fill(~valid, 0.0)
    result = F.interpolate(values.view(1, 1, -1), size=length,
                           mode="linear", align_corners=False)[0, 0]
    if input_mask is not None:
        valid = _cpu(input_mask).flatten().bool()
        if valid.numel() != length:
            raise ValueError(_project_message('project_check_022'))
        result.masked_fill_(~valid, 0.0)
    return result


def save_sequence_overlay(sample: torch.Tensor, evidence: torch.Tensor, path: Path,
                          title: str, alpha: float, cfg: Mapping[str, Any],
                          mask: torch.Tensor | None = None,
                          delta: torch.Tensor | None = None) -> str:
    """Render per-class 1-D token evidence alongside a BF/BLD input.

    Input channels are independently rescaled *only for display* so that all
    leads can be inspected. The signed evidence is kept on its own scale.
    Padded positions are masked; there is no fake H/W interpretation for ECG.
    """
    x = _cpu(sample).numpy()
    if x.ndim == 1:  # BF: individual features rather than time samples
        x = x[:, None]
        horizontal = "Feature index"
    elif x.ndim == 2:
        horizontal = "Sample / token index"
    else:
        raise ValueError(_project_message('project_check_023'))
    length, n_channels = x.shape
    ev = _cpu(evidence).numpy().reshape(-1)
    if len(ev) != length:
        raise ValueError(_project_message('project_check_018'))
    valid = np.ones(length, dtype=bool) if mask is None else _cpu(mask).numpy().astype(bool).reshape(-1)
    if valid.size != length:
        raise ValueError(_project_message('project_check_019'))
    if not valid.any():
        raise ValueError(_project_message('project_check_020'))
    x = x.copy()
    x[~valid] = np.nan
    ev = ev.copy()
    ev[~valid] = np.nan
    vmin, vmax = _fixed_range(ev)
    scale = max(abs(vmin), abs(vmax), 1e-6)
    # Rendering 5,000 ECG positions * 12 leads * many epochs is expensive.
    # Decimate ONLY the displayed points; fusion, mask and evidence alignment
    # remain at the original full sequence resolution.
    max_points = max(100, int(cfg.get("max_plot_points", 2000)))
    plot_indices = np.linspace(0, length-1, min(length, max_points), dtype=int)
    max_leads = min(n_channels, max(1, int(cfg.get("max_signal_channels", 12))))
    traces = []
    for channel in range(max_leads):
        values = x[:, channel]
        center = float(np.nanmedian(values))
        deviation = float(np.nanquantile(np.abs(values - center), .98))
        deviation = max(deviation, 1e-6)
        traces.append(np.clip((values[plot_indices] - center) / deviation, -1.2, 1.2) + channel * 2.8)
    low, high = -1.4, (max_leads - 1) * 2.8 + 1.4
    panels = 4 if bool(cfg.get("show_delta_panel", False)) and (delta is not None or (cfg.get("auto_layout", True) and cfg.get("_layout_delta_available", True))) else 3
    style = _style(cfg)
    plt = _plt()
    fig, axes = plt.subplots(1, panels, figsize=tuple(style["figure"]["figsize"]),
                             facecolor=style["figure"]["facecolor"])
    axes = np.asarray(axes).reshape(-1)
    sample_positions = plot_indices

    def lines(ax):
        for j, waveform in enumerate(traces):
            ax.plot(sample_positions, waveform, linewidth=.65, color="#222222", alpha=.9)
        ax.set_ylim(low, high)
        ax.set_xlim(0, max(1, length - 1))
        ax.set_yticks([j * 2.8 for j in range(max_leads)])
        ax.set_yticklabels([f"Channel {j}" for j in range(max_leads)], fontsize=8)

    lines(axes[0])
    axes[0].set_title("Input (channels independently scaled)")
    ev2 = np.ma.masked_invalid(ev[plot_indices][np.newaxis, :])
    im = axes[1].imshow(ev2, cmap=style["colormap"]["evidence"],
                        vmin=-scale, vmax=scale, aspect="auto",
                        interpolation="nearest", extent=(-.5, length - .5, 0, 1))
    axes[1].set_yticks([])
    axes[1].set_title("Signed target-label token evidence")
    evidence_bar = fig.colorbar(im, ax=axes[1], fraction=.046, pad=.035)
    intensity = np.where(np.isfinite(ev[plot_indices]), np.clip(np.abs(ev[plot_indices]) / scale, 0, 1) * alpha, 0)
    axes[2].imshow(ev2, cmap=style["colormap"]["overlay"],
                   vmin=-scale, vmax=scale, aspect="auto",
                   extent=(-.5, length - .5, low, high),
                   alpha=intensity[np.newaxis, :], interpolation="nearest")
    lines(axes[2])
    axes[2].set_title(f"Evidence on signal (alpha={alpha:.2f})")
    if panels == 4:
        diff = np.zeros_like(ev) if delta is None else _cpu(delta).numpy().reshape(-1).copy()
        diff[~valid] = np.nan
        axes[3].plot(sample_positions, diff[plot_indices], linewidth=.8)
        axes[3].axhline(0, linewidth=.5, color="gray")
        axes[3].set_title("Change from first recorded frame")
    for ax in axes:
        ax.set_xlabel(horizontal)
    _apply_plot_style(fig, axes, [(1, evidence_bar)], cfg, alpha=alpha)
    header_size = (float(style["header"]["fontsize"]) if "fontsize" in _style_overrides(cfg, "header")
                   else min(12, float(style["header"]["fontsize"])))
    if cfg.get("auto_layout", True):
        from common.visualization.layout import adaptive_figure
        fig.set_dpi(int(style["figure"]["dpi"]))
        panel_width = min(7.5, max(3.8, 4.0 + math.log10(max(32, length) / 128) * .85))
        panel_height = min(8.0, max(2.2, 1.2 + .28 * max_leads))
        adaptive_figure(fig, axes, cfg, path, "sequence", (panel_width, panel_height),
                        title=title, header_fontsize=header_size,
                        header_weight=style["header"]["fontweight"], colorbars=[(1, evidence_bar)])
    else:
        fig.suptitle(title, fontsize=header_size,
                     fontweight=style["header"]["fontweight"], ha=_style_overrides(cfg, "header").get("align", "center"), **_header_style(cfg, position=True))
        _fixed_caption(fig, cfg)
        fig.tight_layout(rect=(0, 0, 1, .88))
        margins = {key: value for key, value in _style_overrides(cfg, "layout").items() if key in {"left", "right", "bottom", "top", "wspace"}}
        if margins:
            fig.subplots_adjust(**margins)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(style["figure"]["dpi"]),
                bbox_inches=None if cfg.get("auto_layout", True) else "tight", facecolor=style["figure"]["facecolor"])
    plt.close(fig)
    return str(path)


def _multi_targets(cfg: Mapping[str, Any], record: Mapping[str, Any]) -> list[int]:
    """Freeze target labels from the *best* model for every replay frame."""
    truth = [int(v) for v in record["true_labels"]]
    prediction = [int(v) for v in record["predicted_labels"]]
    c = len(truth)
    mode = str(cfg.get("target_mode", "best_pred")).lower().strip()
    if mode == "all":
        targets = list(range(c))
    elif mode == "selected":
        targets = [int(v) for v in cfg.get("target_classes", [])]
        if not targets:
            raise ValueError(_project_message('project_check_028'))
    elif mode == "fixed":
        targets = [int(cfg.get("target_class", 0))]
    elif mode == "true":
        targets = [i for i, v in enumerate(truth) if v == 1]
    elif mode in {"pred", "best_pred"}:
        targets = [i for i, v in enumerate(prediction) if v == 1]
    else:
        raise ValueError(f"Unknown multi-label target_mode: {mode}")
    # An all-negative example still has meaningful negative evidence; choose
    # the highest logit, and record this fallback in the summary.
    if not targets:
        targets = [int(np.argmax(record["best_logits"]))]
    if any(v < 0 or v >= c for v in targets):
        raise ValueError(f"Target labels {targets} outside [0, {c - 1}]")
    return list(dict.fromkeys(targets))


def _threshold_margin(logits: torch.Tensor, threshold: float) -> torch.Tensor:
    eps = 1e-7
    v = min(1 - eps, max(eps, float(threshold)))
    boundary = math.log(v / (1 - v))
    return (logits - boundary).abs()


class VisualizationRuntime:
    """Training-lifecycle adapter. Disabled configuration is a strict no-op."""
    def __init__(self, config: Mapping[str, Any], bundle, runtime, device: torch.device, amp: bool | torch.dtype):
        self.config = config
        self.bundle = bundle
        self.runtime = runtime
        self.device = device
        self.amp = amp
        self.cfg = dict(config.get("visualization", {}))
        self.enabled = bool(self.cfg.get("enabled", False))
        from common.visualization.layout import VISUALIZATION_DIRECTORY
        from common.output_paths import default_stage_output
        self.root = (Path(getattr(runtime, "visualization_dir", None) or
                          default_stage_output(runtime.output_dir, VISUALIZATION_DIRECTORY))
                     if runtime is not None else Path(VISUALIZATION_DIRECTORY))
        self.replay_dir = self.root / "replay_states"
        self.process_dir = getattr(runtime, "checkpoint_dir", None)
        self.baselines: dict[str, torch.Tensor] = {}
        self.replay: list[tuple[int, Path]] = []
        self.multi_label = config.get("task", {}).get("type") == "multi_label"
        self.threshold = float(config.get("evaluation", {}).get("threshold", {}).get("value", .5))
        self.compact_header = bool(self.cfg.get("compact_header", False))
        self._layout_cache: dict[str, Any] = {}
        if self.multi_label and not 0 <= self.threshold <= 1:
            raise ValueError(_project_message('project_check_024'))

    def _plot_config(self, *, delta_available=True):
        """Share only display geometry across replay frames, outside saved config."""
        settings = dict(self.cfg)
        if not bool(settings.get("auto_layout", True)):
            return settings
        count = int(self.bundle.label_spec.num_classes)
        names = [_figure_class_name(self.bundle, index) for index in range(count)]
        longest = max(names, key=len, default="Class 0")
        if self.multi_label:
            reserve = (
                f"epoch_999999999999 | validation sample 999999999999 | Target: {longest} [C{max(0, count - 1)}]\n"
                "True: 1 | Pred: 1 (TP) | sigmoid=1.0000 | threshold=0.9999 | logit=-999999.9999"
            )
        else:
            reserve = (
                "epoch_999999999999 | Sample 999999999999\n"
                f"True: {longest} | Pred: {longest} ✓\n"
                + " | ".join(f"Logit C{index}: -999999.999999" for index in range(count))
                + f"\nTarget: {longest} | Competitor: {longest} | Target Margin: -999999.999999"
            )
        settings["_layout_cache"] = self._layout_cache
        settings["_layout_header_reserve"] = reserve
        settings["_layout_delta_available"] = bool(delta_available)
        return settings

    def begin(self, model: nn.Module) -> None:
        if not self.enabled:
            return
        if not getattr(self.runtime, 'independent_visualization', False):
            from common.output_paths import VISUALIZATION_OUTPUTS, resolve_output_directory
            self.root = resolve_output_directory(self.root,
                VISUALIZATION_OUTPUTS,
                stage='visualize', clear=True)
            self.replay_dir = self.root / 'replay_states'
        self.root.mkdir(parents=True, exist_ok=True)
        if bool(self.cfg.get("include_epoch0", True)) and int(self.cfg.get("replay_interval", 10)) > 0:
            self._save_state(model, 0)

    def capture_epoch(self, model: nn.Module, epoch: int) -> None:
        if not self.enabled:
            return
        interval = max(0, int(self.cfg.get("replay_interval", 10)))
        if interval > 0 and int(epoch) % interval == 0:
            self._save_state(model, epoch)

    def _save_state(self, model: nn.Module, epoch: int) -> None:
        if self.process_dir is not None and not self.config.get("output", {}).get("keep_last_process_checkpoints", 0):
            existing = Path(self.process_dir) / f"epoch_{int(epoch):04d}.pt"
            if existing.is_file():
                self.replay.append((int(epoch), existing))
                return
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        path = self.replay_dir / f"epoch_{int(epoch):04d}.pt"
        torch.save({"epoch": int(epoch), "model_state_dict": _state_cpu(model)}, path)
        self.replay.append((int(epoch), path))
        print(_t('runtime_visualization_runtime_419', epoch=epoch, path=path), flush=True)

    def _dataset(self, split: str):
        if split == "train": return self.bundle.train
        if split in {"val", "validation"}: return self.bundle.validation
        if split == "test":
            if self.bundle.test is None: raise ValueError(_t('runtime_visualization_runtime_425'))
            return self.bundle.test
        raise ValueError(_t('runtime_visualization_runtime_427'))

    @torch.no_grad()
    def _scan(self, model: nn.Module, split: str):
        ds = self._dataset(split)
        loader = DataLoader(ds, batch_size=max(1, int(self.config["training"].get("evaluation_batch_size", 32))),
                            shuffle=False, collate_fn=collate_canonical)
        ys, preds, logits_all = [], [], []
        was = model.training
        model.eval()
        try:
            for batch in loader:
                x = batch["x"].to(self.device, dtype=torch.float32)
                mask = batch.get("mask")
                if mask is not None:
                    mask = mask.to(self.device, dtype=torch.bool)
                with _autocast(self.device, self.amp):
                    logits = model(x, mask=mask) if mask is not None else model(x)
                logits = logits.detach().float().cpu()
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Non-finite logits during visualization scan: {split}")
                labels = batch["y"].detach().cpu()
                if self.multi_label:
                    if labels.ndim != 2 or labels.shape != logits.shape:
                        raise ValueError(_project_message('project_check_030'))
                    if not torch.all((labels == 0) | (labels == 1)):
                        raise ValueError(_project_message('project_check_031'))
                    predictions = (torch.sigmoid(logits) >= self.threshold).long()
                    ys.append(labels.long())
                else:
                    predictions = logits.argmax(dim=1)
                    ys.append(labels.long().reshape(-1))
                preds.append(predictions)
                logits_all.append(logits)
        finally:
            model.train(was)
        if not ys:
            raise ValueError(f"Cannot visualize empty dataset: {split}")
        return torch.cat(ys), torch.cat(preds), torch.cat(logits_all)

    @torch.no_grad()
    def _scan_single(self, model: nn.Module, split: str, index: int):
        """Recheck decisions using the same batch=1 input path as rendering.

        AMP/CUDA forward results can differ slightly between a batch and a
        singleton. A label close to the calibrated threshold can flip. Never
        claim a sample is correct/incorrect on the basis of one batch size and
        write its visual explanation using another batch size.
        """
        x, label, mask = self._sample(split, index)
        x = x.to(self.device, dtype=torch.float32)
        mask = None if mask is None else mask.to(self.device, dtype=torch.bool)
        was_training = model.training
        model.eval()
        try:
            with _autocast(self.device, self.amp):
                output = model(x, mask=mask) if mask is not None else model(x)
        finally:
            model.train(was_training)
        if not isinstance(output, torch.Tensor) or output.ndim != 2 or output.size(0) != 1:
            raise ValueError(_project_message('project_check_025'))
        scores = output[0].detach().float().cpu()
        if not torch.isfinite(scores).all():
            raise ValueError(f'Non-finite single-sample logits: {split}[{index}]')
        true_labels = label.detach().long().cpu().reshape(-1)
        if len(true_labels) != len(scores):
            raise ValueError(_project_message('project_check_026'))
        predicted = (torch.sigmoid(scores) >= self.threshold).long()
        return true_labels, predicted, scores

    def _splits(self):
        raw = str(self.cfg.get("split", "val")).lower()
        if raw == "all":
            return ["train", "val"] + (["test"] if self.bundle.test is not None else [])
        return ["val" if raw == "validation" else raw]

    def _select(self, model: nn.Module):
        mode = str(self.cfg.get("sample_mode", "indices")).lower()
        selected: dict[str, list[dict[str, Any]]] = {}
        for split in self._splits():
            y, p, logits = self._scan(model, split)
            rows: list[dict[str, Any]] = []
            num_classes = int(logits.size(1))
            # A compact cache avoids recomputing candidates at batch size 1.
            # Only chosen candidates (or replacements after a threshold flip)
            # require an additional forward; ordinary full-dataset scanning is
            # still done in efficient batches above.
            singleton_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

            def single_at(index: int):
                if index not in singleton_cache:
                    singleton_cache[index] = self._scan_single(model, split, index)
                return singleton_cache[index]

            selection_label = int(self.cfg.get("selection_label", -1)) if self.multi_label else -1
            if self.multi_label and not (-1 <= selection_label < num_classes):
                raise ValueError(f"selection_label must be -1 or 0..{num_classes - 1}")
            if self.multi_label:
                correct = (y == p).all(dim=1) if selection_label == -1 else (y[:,selection_label] == p[:,selection_label])
            else:
                correct = y == p
            indices: list[int] = []
            if mode == "indices":
                raw = self.cfg.get("sample_indices", [0])
                indices = [int(v) for v in (raw if isinstance(raw, list) else [raw])]
                if not indices:
                    raise ValueError(_t('visual_sample_indices_empty', split=split))
                invalid = [i for i in indices if not -len(y) <= i < len(y)]
                if invalid:
                    raise ValueError(_t('visual_sample_index_out_of_range',
                        indices=', '.join(map(str, invalid)), split=split,
                        count=len(y), lower=-len(y), upper=len(y) - 1))
                indices = [i if i >= 0 else len(y) + i for i in indices]
            elif mode in {"correct", "incorrect", "both"}:
                right = torch.where(correct)[0].tolist()
                wrong = torch.where(~correct)[0].tolist()
                if self.multi_label:
                    used: set[int] = set()
                    def append_verified(want_correct: bool, count: int, preferred: list[int], fallback: list[int]):
                        found = 0
                        # Begin with candidates predicted by the batch scan, but
                        # also consider its opposite pool if precision changes
                        # around the decision threshold at batch size 1.
                        for candidate in (*preferred, *fallback):
                            if found >= count:
                                break
                            i = int(candidate)
                            if i in used:
                                continue
                            actual_y, actual_p, _ = single_at(i)
                            matched = bool((actual_y == actual_p).all()) if selection_label == -1 else bool(actual_y[selection_label] == actual_p[selection_label])
                            if matched == want_correct:
                                indices.append(i)
                                used.add(i)
                                found += 1
                    if mode in {"correct", "both"}:
                        append_verified(True, max(0, int(self.cfg.get("correct_count", 1))), right, wrong)
                    if mode in {"incorrect", "both"}:
                        append_verified(False, max(0, int(self.cfg.get("incorrect_count", 1))), wrong, right)
                else:
                    if mode in {"correct", "both"}:
                        indices += right[:max(0, int(self.cfg.get("correct_count", 1)))]
                    if mode in {"incorrect", "both"}:
                        indices += wrong[:max(0, int(self.cfg.get("incorrect_count", 1)))]
            elif mode == "logit_extremes":
                large = max(0, int(self.cfg.get("logit_large_count", 1)))
                small = max(0, int(self.cfg.get("logit_small_count", 1)))
                filt = str(self.cfg.get("logit_candidate_filter", "all"))
                if self.multi_label:
                    margins = _threshold_margin(logits, self.threshold)
                    if filt == "correct_per_class":
                        for cls in range(num_classes):
                            candidates = torch.where((y[:,cls] == 1) & (p[:,cls] == 1))[0]
                            order = candidates[torch.argsort(margins[candidates, cls])] if len(candidates) else candidates
                            indices += order.flip(0)[:large].tolist() + order[:small].tolist()
                    else:
                        cls = int(self.cfg.get("logit_filter_class", 0)) if filt == "correct_class" else (selection_label if selection_label >= 0 else int(self.cfg.get("target_class", 0)))
                        if cls < 0 or cls >= num_classes:
                            raise ValueError(_project_message('project_check_034'))
                        candidates = (torch.where((y[:,cls] == 1) & (p[:,cls] == 1))[0]
                                      if filt == "correct_class" else torch.arange(len(y)))
                        order = candidates[torch.argsort(margins[candidates,cls])] if len(candidates) else candidates
                        indices = order.flip(0)[:large].tolist() + order[:small].tolist()
                else:
                    if logits.size(1) < 2:
                        raise ValueError(_t('runtime_visualization_runtime_471'))
                    values, _ = torch.topk(logits, 2, dim=1)
                    margins = values[:,0] - values[:,1]
                    if filt == "correct_per_class":
                        for cls in range(num_classes):
                            cand = torch.where((y == cls) & (p == cls))[0]
                            order = cand[torch.argsort(margins[cand])] if len(cand) else cand
                            indices += order.flip(0)[:large].tolist() + order[:small].tolist()
                    else:
                        cls = int(self.cfg.get("logit_filter_class", 0))
                        cand = (torch.where((y == cls) & (p == cls))[0]
                                if filt == "correct_class" else torch.arange(len(y)))
                        order = cand[torch.argsort(margins[cand])] if len(cand) else cand
                        indices = order.flip(0)[:large].tolist() + order[:small].tolist()
            else:
                raise ValueError(_t('runtime_visualization_runtime_493'))
            seen: set[int] = set()
            for index in indices:
                i = int(index)
                if i in seen:
                    continue
                seen.add(i)
                if self.multi_label:
                    # Record exactly the decisions that the renderer will show,
                    # not batch-scanned logits that can flip at the threshold.
                    single_y, single_p, single_logits = single_at(i)
                    vals = [float(v) for v in single_logits]
                    truth = single_y.int().tolist()
                    predicted = single_p.int().tolist()
                    confidences = _threshold_margin(single_logits, self.threshold).tolist()
                    selection_correct = (bool((single_y == single_p).all()) if selection_label == -1
                                         else bool(single_y[selection_label] == single_p[selection_label]))
                    row: dict[str, Any] = {
                        "index": i, "sample_id": str(self._dataset(split)[i].get("sample_id", i)),
                        "true_labels": truth, "predicted_labels": predicted,
                        "correct": bool((single_y == single_p).all()),
                        "selection_correct": selection_correct,
                        "selection_label": selection_label,
                        "best_logits": vals, "best_probabilities": torch.sigmoid(single_logits).tolist(),
                        "decision_threshold": self.threshold,
                        "label_correct": (single_y == single_p).tolist(),
                        "label_confidence_margins": confidences,
                    }
                    row["targets"] = _multi_targets(self.cfg, row)
                    row["target_fallback"] = (str(self.cfg.get("target_mode", "best_pred")) in {"true", "pred", "best_pred"}
                                             and not any(truth if self.cfg.get("target_mode") == "true" else predicted))
                    row["logit_margin"] = float(confidences[row["targets"][0]])
                else:
                    vals = [float(v) for v in logits[i]]
                    margin = float(torch.topk(logits[i], min(2, num_classes)).values.diff().abs().sum()) if num_classes >= 2 else 0.0
                    row = {"index": i, "true_label": int(y[i]), "predicted_label": int(p[i]),
                           "correct": bool(y[i] == p[i]), "best_logits": vals,
                           "best_runner_up_class": _competitor(vals, int(p[i])),
                           "logit_margin": margin}
                rows.append(row)
            selected[split] = rows
        return selected

    def _sample(self, split: str, index: int):
        item = self._dataset(split)[index]
        x = item["x"].unsqueeze(0)
        y = item["y"].detach().long().cpu()
        if not self.multi_label:
            y = int(y.item())
        mask = item.get("mask")
        if mask is not None:
            mask = mask.unsqueeze(0)
        return x, y, mask

    def _baseline_delta(self, key: str, value: torch.Tensor):
        cpu = _cpu(value)
        if key not in self.baselines or self.baselines[key].shape != cpu.shape:
            self.baselines[key] = cpu.clone()
        return cpu - self.baselines[key]

    @torch.no_grad()
    def _render_sample(self, model: nn.Module, split: str, selected: Mapping[str, Any], tag: str):
        if self.multi_label:
            return self._render_multi_sample(model, split, selected, tag)
        idx = int(selected["index"]); x, true_label, mask = self._sample(split, idx)
        xd = x.to(self.device, dtype=torch.float32); md = None if mask is None else mask.to(self.device, dtype=torch.bool)
        was=model.training; model.eval()
        try:
            with _autocast(self.device, self.amp):
                logits, extra, model_input = _forward_details(model, xd, md)
        finally:
            model.train(was)
        pred=int(logits.float().argmax(1)[0]); vals=[float(v) for v in logits.float().cpu()[0]]
        target=_target_class(self.cfg, logits, true_label, int(selected["predicted_label"]) if str(self.cfg.get("target_mode","best_pred"))=="best_pred" else None)
        comp=_competitor(vals,target)
        base=self.root/tag/f"{split}_sample_{idx:05d}"
        title=(f"{tag} | Sample {idx}\nTrue: {_figure_class_name(self.bundle,true_label)} | Pred: {_figure_class_name(self.bundle,pred)} {'✓' if pred==true_label else '✗'}" if self.compact_header else
               f"{tag} | Sample {idx}\nTrue: {_figure_class_name(self.bundle,true_label)} | Pred: {_figure_class_name(self.bundle,pred)} {'✓' if pred==true_label else '✗'}\n"+
               " | ".join(f"Logit C{i}: {v:.6f}" for i,v in enumerate(vals))+
               (f"\nTarget: {_figure_class_name(self.bundle,target)} | Competitor: {_figure_class_name(self.bundle,comp)} | Target Margin: {vals[target]-vals[comp]:+.6f}" if comp is not None else ""))
        if self.compact_header and comp is not None:
            title += f"\nTarget: {_figure_class_name(self.bundle,target)} | Competitor: {_figure_class_name(self.bundle,comp)}"
        kind=str(self.config["model"]["type"])
        saved=[]
        if kind=="landmark3d":
            stage=base/"stage1_direct3d"
            names = list(self.cfg.get("score_types",["response","dist"]))
            if bool(self.cfg.get("save_primary_figure",True)) and "response" not in names:
                names.insert(0,"response")
            for name in names:
                if name in extra and (bool(self.cfg.get("save_landmark_heatmaps",False)) or (name=="response" and bool(self.cfg.get("save_primary_figure",True)))):
                    saved += save_landmark_heatmap(extra[name],stage/f"{name}_heatmap.png",name,int(self.cfg.get("topk",10)),int(self.cfg.get("max_landmarks_to_plot",32)),int(self.cfg.get("full_heatmap_max_tokens",256)),int(self.cfg.get("render_dpi",220)),cfg=self._plot_config())
        elif kind=="landmark4d":
            stage=base/"stage2_direct4d"
            reassign=extra.get("reassign")
            if reassign is not None:
                ev=_cpu(reassign[0,target]); delta=self._baseline_delta(f"{split}:{idx}:4d:{target}",ev)
                for alpha in self.cfg.get("overlay_alphas",[self.cfg.get("overlay_alpha",.5)]):
                    if bool(self.cfg.get("save_raw_evidence",False)):
                        saved.append(save_spatial_overlay(model_input[0],ev,stage/f"class_{target}_overlay_alpha_{float(alpha):.2f}.png",title,float(alpha),self._plot_config(),delta))
                if comp is not None:
                    margin=_cpu(reassign[0,target]-reassign[0,comp]); d=self._baseline_delta(f"{split}:{idx}:4dmargin:{target}:{comp}",margin)
                    if bool(self.cfg.get("save_raw_evidence",False)):
                        saved.append(save_spatial_overlay(model_input[0],margin,stage/"direct4d_target_margin_raw_overlay.png",title+"\nDirect4D target-vs-competitor margin",float(self.cfg.get("overlay_alpha",.5)),self._plot_config(),d))
                    roi=_fuse_roi([margin],self.cfg)
                    if bool(self.cfg.get("save_normalized_figure",False)):
                        saved.append(save_spatial_overlay(model_input[0],roi["direction"],stage/"direct4d_target_margin_norm_mean_overlay.png",title+"\nNormalized decision margin",float(self.cfg.get("overlay_alpha",.5)),self._plot_config(delta_available=False),None))
                    if bool(self.cfg.get("save_primary_figure",True)):
                        saved.append(save_spatial_overlay(model_input[0],roi["signed_roi"],stage/"direct4d_target_margin_consensus_roi_overlay.png",title+"\nConsensus ROI",float(self.cfg.get("overlay_alpha",.5)),self._plot_config(delta_available=False),None))
        elif kind in {"cnn","attention"}:
            stage=base/("stage3_cnn" if kind=="cnn" else "stage4_attention")
            local=list(extra.get("localEvidenceList",[])); shapes=list(extra.get("shapeList",[])); masks=list(extra.get("maskList",[])); maps=[]
            for j,evidence in enumerate(local):
                if comp is None: continue
                margin=_cpu(evidence[0,:,target]-evidence[0,:,comp])
                sd=stage/f"scale_{j:02d}"
                scale_mask=masks[j][0] if j<len(masks) and masks[j] is not None else None
                if model_input.ndim==4:
                    shape=shapes[j] if j<len(shapes) else ()
                    if len(shape)==2 and int(shape[0])*int(shape[1])==margin.numel():
                        if scale_mask is not None:
                            margin=margin.masked_fill(~_cpu(scale_mask).bool(),0)
                        hw=_project_grid(margin.view(*shape),(int(model_input.size(2)),int(model_input.size(3))))
                        if mask is not None:
                            hw=hw*_cpu(mask[0]).float()
                    else:
                        L=margin.numel(); side=int(round(math.sqrt(L)))
                        hw=_project_grid(margin.view(side,L//side),(int(model_input.size(2)),int(model_input.size(3)))) if side and L%side==0 else None
                    if hw is not None:
                        maps.append(hw)
                        delta=self._baseline_delta(f"{split}:{idx}:{kind}:{j}",hw)
                        if bool(self.cfg.get("save_scale_figures",False)):
                            saved.append(save_spatial_overlay(model_input[0],hw,sd/"target_vs_competitor_margin_overlay.png",title+f"\n{kind} scale/layer {j}",float(self.cfg.get("overlay_alpha",.5)),self._plot_config(),delta,reference_layout=(kind=="cnn")))
                elif model_input.ndim in (2,3):
                    shape=shapes[j] if j<len(shapes) else ()
                    if len(shape)!=1 or int(shape[0])!=margin.numel():
                        raise ValueError(f"Invalid sequence evidence shape for {kind} scale {j}: {shape}")
                    line=_project_sequence(margin,int(model_input.size(1)),scale_mask,mask[0] if mask is not None else None)
                    maps.append(line)
                    delta=self._baseline_delta(f"{split}:{idx}:{kind}:{j}",line)
                    if bool(self.cfg.get("save_scale_figures",False)):
                        saved.append(save_sequence_overlay(model_input[0],line,sd/"target_vs_competitor_margin_overlay.png",title+f"\n{kind} scale/layer {j}",float(self.cfg.get("overlay_alpha",.5)),self._plot_config(),mask[0] if mask is not None else None,delta))
            if maps:
                roi=_fuse_roi(maps,self.cfg)
                for tensor,name,option in ((roi["direction"],"global_target_margin_norm_mean_overlay.png","save_normalized_figure"),(roi["signed_roi"],"global_target_margin_consensus_roi_overlay.png","save_primary_figure"),(roi["hard"],"global_target_margin_consensus_roi_mask_overlay.png","save_roi_mask")):
                    if not bool(self.cfg.get(option,option=="save_primary_figure")): continue
                    if model_input.ndim==4:
                        saved.append(save_spatial_overlay(model_input[0],tensor,stage/name,title+f"\n{kind} multi-layer evidence fusion",float(self.cfg.get("overlay_alpha",.5)),self._plot_config(delta_available=False),None,reference_layout=(kind=="cnn")))
                    else:
                        saved.append(save_sequence_overlay(model_input[0],tensor,stage/name,title+f"\n{kind} multi-layer evidence fusion",float(self.cfg.get("overlay_alpha",.5)),self._plot_config(delta_available=False),mask[0] if mask is not None else None))
        print(_t('runtime_visualization_runtime_588', tag=tag,
                 split=_t('data_split_' + split), idx=idx, p3=len(saved)), flush=True)
        return saved

    @torch.no_grad()
    def _render_multi_sample(self, model: nn.Module, split: str,
                             selected: Mapping[str, Any], tag: str) -> list[str]:
        """Independent sigmoid-label explanations; never use top-two class margins."""
        idx = int(selected["index"])
        x, true_labels, mask = self._sample(split, idx)
        xd = x.to(self.device, dtype=torch.float32)
        md = None if mask is None else mask.to(self.device, dtype=torch.bool)
        was = model.training
        model.eval()
        try:
            with _autocast(self.device, self.amp):
                logits, extra, model_input = _forward_details(model, xd, md)
        finally:
            model.train(was)
        vals = [float(v) for v in logits[0].detach().float().cpu()]
        probs = torch.sigmoid(logits[0].detach().float().cpu())
        prediction = (probs >= self.threshold).long().tolist()
        truth = [int(v) for v in true_labels.tolist()]
        if len(vals) != len(truth):
            raise ValueError(_project_message('project_check_027'))
        root = self.root / tag / f"{split}_sample_{idx:05d}"
        root.mkdir(parents=True, exist_ok=True)
        kind = str(self.config["model"]["type"])
        saved: list[str] = []
        alpha = float(self.cfg.get("overlay_alpha", .5))
        input_mask = None if mask is None else mask[0]
        if kind == "landmark3d":
            generic = root / "stage1_direct3d" / "class_agnostic"
            for score_type in self.cfg.get("score_types", ["response", "dist"]):
                if score_type in extra and bool(self.cfg.get("save_landmark_heatmaps", False)):
                    saved += save_landmark_heatmap(extra[score_type], generic / f"{score_type}_heatmap.png",
                                                  f"{score_type} (class-agnostic)",
                                                  int(self.cfg.get("topk", 10)),
                                                  int(self.cfg.get("max_landmarks_to_plot", 32)),
                                                  int(self.cfg.get("full_heatmap_max_tokens", 256)),
                                                  int(self.cfg.get("render_dpi", 220)), cfg=self._plot_config())
        for target in selected["targets"]:
            target = int(target)
            cls_name = _class_name(self.bundle, target)
            base = root / f"target_{target:02d}_{_safe(cls_name, 32)}"
            decision = "TP" if truth[target] and prediction[target] else ("TN" if not truth[target] and not prediction[target] else ("FP" if prediction[target] else "FN"))
            title = (f"{tag} | {split} sample {idx} | Target: {_figure_class_name(self.bundle, target)} [C{target}]\n"
                     f"True: {truth[target]} | Pred: {prediction[target]} ({decision}) | threshold={self.threshold:.4f}" if self.compact_header else
                     f"{tag} | {split} sample {idx} | Target: {_figure_class_name(self.bundle, target)} [C{target}]\n"
                     f"True: {truth[target]} | Pred: {prediction[target]} ({decision}) | "
                     f"sigmoid={float(probs[target]):.4f} | threshold={self.threshold:.4f} | "
                     f"logit={vals[target]:+.4f}")
            metadata = {
                "task_type": "multi_label", "split": split, "sample_index": idx,
                "sample_id": str(selected.get("sample_id", idx)),
                "frame": tag, "model_kind": kind,
                "true_labels": truth, "predicted_labels": prediction,
                "true_label_names": [_class_name(self.bundle, j) for j,v in enumerate(truth) if v],
                "predicted_label_names": [_class_name(self.bundle, j) for j,v in enumerate(prediction) if v],
                "logits": vals, "probabilities": [float(v) for v in probs],
                "threshold": self.threshold, "target_label": target,
                "target_name": cls_name, "target_confusion": decision,
                "signed_evidence_semantics": "positive supports this independent label; negative opposes it",
                "spatial_or_sequence_alignment": "interpolated for display, not an exact inverse model attribution",
            }
            if kind == "landmark3d":
                evidence = extra.get("reassign")
                if evidence is None:
                    raise ValueError(_project_message('project_check_029'))
                seq = _project_sequence(evidence[0, :, target], model_input.size(1), input_mask=input_mask)
                delta = self._baseline_delta(f"{split}:{idx}:3d:{target}", seq)
                path = base / "stage1_direct3d" / "target_token_evidence_overlay.png"
                if bool(self.cfg.get("save_primary_figure", True)):
                    saved.append(save_sequence_overlay(model_input[0], seq, path, title, alpha, self._plot_config(), input_mask, delta))
                metadata["evidence_source"] = "LandMarkLayer3D reassign, class-specific"
            elif kind == "landmark4d":
                ev = extra.get("reassign")
                if ev is None:
                    raise ValueError(_project_message('project_check_032'))
                target_map = _cpu(ev[0, target])
                stage = base / "stage2_direct4d"
                delta = self._baseline_delta(f"{split}:{idx}:4d:{target}", target_map)
                for alpha_index, a in enumerate(self.cfg.get("overlay_alphas", [alpha])):
                    if bool(self.cfg.get("save_raw_evidence", False)) or (alpha_index == 0 and bool(self.cfg.get("save_primary_figure", True))):
                        saved.append(save_spatial_overlay(model_input[0], target_map,
                                     stage / f"target_evidence_overlay_alpha_{float(a):.2f}.png",
                                     title, float(a), self._plot_config(), delta))
                metadata["evidence_source"] = "LandMarkLayer4D reassign, class-specific"
            elif kind in {"cnn", "attention"}:
                stage = base / ("stage3_cnn" if kind == "cnn" else "stage4_attention")
                local = list(extra.get("localEvidenceList", []))
                shapes = list(extra.get("shapeList", []))
                masks = list(extra.get("maskList", []))
                maps: list[torch.Tensor] = []
                for j, evidence in enumerate(local):
                    if target >= evidence.size(-1):
                        raise ValueError(_project_message('project_check_033'))
                    local_values = _cpu(evidence[0, :, target])
                    scale_mask = masks[j][0] if j < len(masks) and masks[j] is not None else None
                    folder = stage / f"scale_{j:02d}"
                    shape = shapes[j] if j < len(shapes) else ()
                    if model_input.ndim == 4:
                        if len(shape) != 2 or shape[0] * shape[1] != local_values.numel():
                            raise ValueError(f"Invalid spatial grid shape at scale {j}: {shape}")
                        if scale_mask is not None:
                            local_values = local_values.masked_fill(~_cpu(scale_mask).bool(), 0)
                        project = _project_grid(local_values.view(*shape), (int(model_input.size(2)), int(model_input.size(3))))
                        if input_mask is not None:
                            project = project * _cpu(input_mask).float()
                        maps.append(project)
                        delta = self._baseline_delta(f"{split}:{idx}:{kind}:{j}:{target}", project)
                        if bool(self.cfg.get("save_scale_figures", False)):
                            saved.append(save_spatial_overlay(model_input[0], project,
                                         folder / "target_label_evidence_overlay.png", title + f"\n{kind} layer/scale {j}",
                                         alpha, self._plot_config(), delta))
                    elif model_input.ndim in (2, 3):
                        if len(shape) != 1 or shape[0] != local_values.numel():
                            raise ValueError(f"Invalid sequence token count at scale {j}: {shape}")
                        input_len = int(model_input.size(1)) if model_input.ndim == 3 else int(model_input.size(1))
                        project = _project_sequence(local_values, input_len, scale_mask, input_mask)
                        maps.append(project)
                        delta = self._baseline_delta(f"{split}:{idx}:{kind}:{j}:{target}", project)
                        if bool(self.cfg.get("save_scale_figures", False)):
                            saved.append(save_sequence_overlay(model_input[0], project,
                                         folder / "target_label_evidence_overlay.png", title + f"\n{kind} layer/scale {j}",
                                         alpha, self._plot_config(), input_mask, delta))
                    else:
                        raise ValueError(f"Unsupported model input ndim: {model_input.ndim}")
                if not maps:
                    raise ValueError(f"No interpretable evidence returned from {kind}")
                roi = _fuse_roi(maps, self.cfg)
                for tensor, name, option in ((roi["direction"], "global_target_evidence_norm_mean_overlay.png", "save_normalized_figure"),
                                             (roi["signed_roi"], "global_target_evidence_consensus_roi_overlay.png", "save_primary_figure"),
                                             (roi["hard"], "global_target_evidence_consensus_roi_mask_overlay.png", "save_roi_mask")):
                    if not bool(self.cfg.get(option, option == "save_primary_figure")):
                        continue
                    path = stage / name
                    if model_input.ndim == 4:
                        saved.append(save_spatial_overlay(model_input[0], tensor, path,
                                     title + f"\n{kind} {('single-layer' if len(maps) == 1 else 'multi-layer')} label evidence", alpha, self._plot_config(delta_available=False)))
                    else:
                        saved.append(save_sequence_overlay(model_input[0], tensor, path,
                                     title + f"\n{kind} {('single-layer' if len(maps) == 1 else 'multi-layer')} label evidence", alpha, self._plot_config(delta_available=False), input_mask))
                metadata["evidence_source"] = "Local per-label reassign for each scale/layer"
                metadata["readout"] = str(getattr(model, "readout", "unknown"))
                metadata["diagnostic_only"] = metadata["readout"] in {"pool", "pooled", "scale"}
                metadata["scales"] = len(maps)
                metadata["roi_threshold"] = float(roi["threshold"])
            else:
                raise ValueError(f"Unsupported visualization model: {kind}")
            atomic_json(base / "frame_metadata.json", metadata)
            saved.append(str(base / "frame_metadata.json"))
        print(_t("visual_multilabel_frame", frame=tag, split=_t("data_split_" + split),
                 index=idx, targets=selected['targets'], saved=len(saved)), flush=True)
        return saved

    def _summarize_video(self, frame_paths: Sequence[str]) -> list[str]:
        from common.visualization.layout import epoch_directory_key
        mode=str(self.cfg.get("video_mode","none")).lower()
        if mode not in {"mp4","gif","both"}: return []
        groups: dict[str,list[tuple[str,Path]]]={}
        for name in frame_paths:
            p = Path(name)
            if p.suffix.lower() != '.png':
                continue
            relative = p.resolve().relative_to(self.root.resolve())
            tag = relative.parts[0]
            if tag == 'best':
                if not bool(self.cfg.get('video_include_best', True)):
                    continue
            elif re.fullmatch(r'epoch_\d+', tag) is None:
                continue
            rel = str(Path(*relative.parts[1:]))
            groups.setdefault(rel, []).append((tag, p))
        for frames in groups.values():
            frames.sort(key=lambda item: epoch_directory_key(item[0]))
        out=self.root/"videos"; saved=[]
        fps=max(.1,float(self.cfg.get("video_fps",5))); min_frames=max(2,int(self.cfg.get("video_min_frames",2)))
        ffmpeg=shutil.which(str(self.cfg.get("ffmpeg_path","ffmpeg")))
        from PIL import Image,ImageDraw
        for rel,frames in groups.items():
            prefix=out/_safe(Path(rel).with_suffix("").as_posix())
            if len(frames)<min_frames:
                # An approved overwrite must not leave a stale video for this plot.
                for extension in ('gif', 'mp4') if mode == 'both' else (mode,):
                    Path(str(prefix) + '.' + extension).unlink(missing_ok=True)
                continue
            out.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="lm_vis_") as td:
                sizes=[]
                for _,p in frames:
                    with Image.open(p) as im: sizes.append(im.size)
                maxw=min(max(w for w,h in sizes),int(self.cfg.get("video_max_width",1920))); maxh=min(max(h for w,h in sizes),int(self.cfg.get("video_max_height",1080)))
                if (bool(self.cfg.get("auto_layout", True))
                        or (str(self.config.get("model", {}).get("type")) == "cnn"
                            and self.bundle.input_spec.input_format == "BCHW" and not self.multi_label)):
                    sourcew, sourceh = max(w for w,h in sizes), max(h for w,h in sizes)
                    ratio = min(1.0, maxw / sourcew, maxh / sourceh)
                    maxw, maxh = max(2, int(round(sourcew * ratio))), max(2, int(round(sourceh * ratio)))
                maxw += maxw%2; maxh += maxh%2
                prepared=[]
                for k,(tag,p) in enumerate(frames):
                    with Image.open(p) as opened:
                        im=opened.convert("RGB"); im.thumbnail((maxw,maxh)); canvas=Image.new("RGB",(maxw,maxh),"white"); canvas.paste(im,((maxw-im.width)//2,(maxh-im.height)//2))
                        if bool(self.cfg.get("draw_frame_label",False)):
                            ImageDraw.Draw(canvas).text((12,12),tag,fill="black")
                        dst=Path(td)/f"frame_{k:06d}.png"; canvas.save(dst); prepared.append(dst)
                if mode in {"gif","both"}:
                    ims=[]
                    try:
                        for p in prepared:
                            with Image.open(p) as im: ims.append(im.convert("P",palette=Image.Palette.ADAPTIVE).copy())
                        gif=Path(str(prefix)+".gif"); ims[0].save(gif,save_all=True,append_images=ims[1:],duration=max(1,int(round(1000/fps))),loop=max(0,int(self.cfg.get("gif_loop",0))),disposal=2); saved.append(str(gif))
                    finally:
                        for im in ims: im.close()
                if mode in {"mp4","both"}:
                    if ffmpeg:
                        mp4=Path(str(prefix)+".mp4"); cmd=[ffmpeg,"-y","-hide_banner","-loglevel","error","-framerate",str(fps),"-i",str(Path(td)/"frame_%06d.png"),"-an","-c:v","libx264","-pix_fmt","yuv420p",str(mp4)]
                        r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                        if r.returncode==0: saved.append(str(mp4))
                        else: print(_t('runtime_visualization_runtime_633', rel=rel, p1=format_exception(RuntimeError(r.stderr[-500:]))),flush=True)
                    else: print(_t('runtime_visualization_runtime_634'),flush=True)
        return saved

    def _resolve_export_output(self, selected, replay_files) -> None:
        """Check only the files this independent drawing operation will write."""
        from common.output_paths import resolve_output_directory
        targets = ['visualization_summary.json']
        tags = [f'epoch_{epoch:04d}' for epoch, _ in replay_files]
        if self.cfg.get('save_best', True):
            tags.append('best')
        for tag in tags:
            for split, rows in selected.items():
                for row in rows:
                    base = f'{tag}/{split}_sample_{row["index"]:05d}'
                    targets.extend((base + '/**/*.png', base + '/**/*.json'))
        mode = self.cfg.get('video_mode', 'none')
        if mode in {'mp4', 'both'}:
            targets.append('videos/*.mp4')
        if mode in {'gif', 'both'}:
            targets.append('videos/*.gif')
        self.root = resolve_output_directory(self.root, targets, stage='visualize')

    def finalize(self, best_model: nn.Module, best_epoch: int | None) -> list[str]:
        if not self.enabled: return []
        selected=self._select(best_model); final_state=_state_cpu(best_model); saved=[]
        replay_files=sorted(self.replay,key=lambda x:x[0])
        # Read process states already present on disk for independent drawing.
        if not replay_files:
            states = {}
            for directory in (self.process_dir, self.replay_dir):
                if directory is None or not Path(directory).is_dir(): continue
                for p in Path(directory).glob("epoch_*.pt"):
                    m=re.fullmatch(r"epoch_(\d+)",p.stem)
                    if m: states[int(m.group(1))] = p
            replay_files=sorted(states.items())
        if getattr(self.runtime, 'independent_visualization', False):
            self._resolve_export_output(selected, replay_files)
        try:
            for epoch,path in replay_files:
                payload=torch.load(path,map_location="cpu",weights_only=False)
                best_model.load_state_dict(payload["model_state_dict"],strict=True)
                for split,rows in selected.items():
                    for row in rows: saved += self._render_sample(best_model,split,row,f"epoch_{epoch:04d}")
            best_model.load_state_dict(final_state,strict=True)
            if bool(self.cfg.get("save_best",True)):
                for split,rows in selected.items():
                    for row in rows: saved += self._render_sample(best_model,split,row,"best")
        finally:
            # Visualization may fail on a single frame; never leave its model at
            # an old replay checkpoint (including exception paths).
            best_model.load_state_dict(final_state,strict=True)
        saved += self._summarize_video(saved)
        if not bool(self.cfg.get("keep_replay_checkpoints",True)):
            shutil.rmtree(self.replay_dir,ignore_errors=True)
        atomic_json(self.root/"visualization_summary.json",{
            "task_type": "multi_label" if self.multi_label else "single_label",
            "decision_threshold": self.threshold if self.multi_label else None,
            "best_epoch": best_epoch, "saved_file_count": len(saved),
            "selected": selected, "configuration": self.cfg,
        })
        return saved
