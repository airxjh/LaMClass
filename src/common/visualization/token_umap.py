#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Token–Landmark joint UMAP visualization for sequence/image models.

This module does not modify model scoring or prediction. It extracts the
projected token features that enter LandMarkLayer3D, extracts the learned
landmark prototypes, fits one UMAP on a fixed reference set, and transforms
both token and landmark points into the same 2-D space.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from common.data_evaluation import collate_canonical


def _fmt_time(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "--:--"
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class Progress:
    """Small terminal progress reporter; no dependency and log-safe."""

    def __init__(self, total: int, enabled: bool = True, stream=None):
        self.total = max(0, int(total))
        self.enabled = bool(enabled)
        self.stream = stream or sys.stderr
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.start = time.monotonic()
        self.completed = 0
        self.last_phase = "starting"
        if self.enabled and not self.tty:
            print(f"LM token UMAP: starting ({self.total} checkpoint(s))", file=self.stream, flush=True)

    def _eta(self) -> float | None:
        elapsed = time.monotonic() - self.start
        if self.completed <= 0 or self.total <= 0:
            return None
        return elapsed * (self.total - self.completed) / self.completed

    def update(self, phase: str, completed: int | None = None, current: str | None = None) -> None:
        if completed is not None:
            self.completed = int(completed)
        self.last_phase = str(phase)
        if not self.enabled or not self.tty:
            return
        elapsed = time.monotonic() - self.start
        eta = self._eta()
        pct = 100.0 * self.completed / self.total if self.total else 0.0
        cur = f" | current: {current}" if current else ""
        text = (f"LM token UMAP | {phase} | checkpoints {self.completed}/{self.total} | "
                f"{pct:.1f}% | elapsed {_fmt_time(elapsed)} | ETA {_fmt_time(eta)}{cur}")
        print("\r" + text, end="", file=self.stream, flush=True)

    def finish(self, success: bool, message: str = "") -> None:
        elapsed = time.monotonic() - self.start
        if self.enabled:
            status = "completed" if success else "failed"
            if self.tty:
                print(file=self.stream)
            print(f"LM token UMAP: {status} | elapsed {_fmt_time(elapsed)}"
                  + (f" | {message}" if message else ""), file=self.stream, flush=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _checkpoint_epoch(path: Path, payload: Mapping[str, Any]) -> int | None:
    epoch = payload.get("epoch")
    if isinstance(epoch, (int, float)):
        return int(epoch)
    import re
    match = re.search(r"epoch[_-]?(\d+)", path.name)
    return int(match.group(1)) if match else None


def _epoch_key(path: Path) -> int:
    import re
    match = re.search(r"epoch[_-]?(\d+)", path.name)
    return int(match.group(1)) if match else -1


def _list_checkpoints(task: Path, weights: Path, checkpoint_dir: str | None,
                      max_checkpoints: int | None, strategy: str = "even") -> list[Path]:
    if checkpoint_dir:
        root = Path(checkpoint_dir).resolve()
    else:
        root = (task.parent / "checkpoints") if task.name == "model" else (task / "checkpoints")
        if not root.is_dir():
            root = task if task.is_dir() else task.parent
    candidates = []
    if root.is_dir():
        for p in root.glob("*.pt"):
            if p.name == "paraDict.pt" or p.name == "bestStatDict.pt":
                continue
            if _epoch_key(p) >= 0:
                candidates.append(p)
    if candidates:
        candidates = sorted(candidates, key=_epoch_key)
        if max_checkpoints and len(candidates) > max_checkpoints and strategy != "all":
            indices = np.linspace(0, len(candidates) - 1, max_checkpoints).round().astype(int)
            candidates = [candidates[i] for i in sorted(set(indices.tolist()))]
        return candidates
    return [weights]


def _select_dataset(bundle: Any, split: str) -> Any:
    key = "validation" if split in {"val", "validation"} else split
    dataset = getattr(bundle, key, None)
    if dataset is None:
        raise ValueError(f"token UMAP: no selected {split} dataset in bundle")
    return dataset


def _sample_indices(dataset: Any, count: int, seed: int, explicit: Sequence[int]) -> list[int]:
    n = len(dataset)
    if explicit:
        indices = [int(i) for i in explicit if 0 <= int(i) < n]
        return indices[:max(1, count)]
    count = max(1, min(int(count), n))
    return sorted(random.Random(seed).sample(range(n), count))


def _model_base(model: Any) -> Any:
    """Return the backbone owning _makeScales and LMHead; no forward rewrite."""
    if hasattr(model, "attention_model") and hasattr(model.attention_model, "_makeScales"):
        return model.attention_model
    if not hasattr(model, "_makeScales"):
        raise ValueError("token UMAP requires a model exposing _makeScales")
    return model


def _landmark_head(base: Any, stage: int) -> Any:
    head = base.LMHead
    if isinstance(head, (torch.nn.ModuleList, list, tuple)):
        if stage < len(head):
            return head[stage]
        return head[-1]
    return head


def _extract_one_checkpoint(base: Any, dataset: Any, cfg: Mapping[str, Any],
                            device: torch.device, precision, stage_index: int):
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["training"]["evaluation_batch_size"]),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=bool(cfg["runtime"].get("pin_memory", False)) and torch.cuda.is_available(),
        collate_fn=collate_canonical,
    )
    tokens, token_meta = [], []
    landmarks = None
    feature_dim = None
    stage_shape = None
    base.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device, dtype=torch.float32)
            mask = batch.get("mask")
            if mask is not None:
                mask = mask.to(device)
            with torch.autocast("cuda", enabled=precision.autocast, dtype=torch.float16):
                made = base._makeScales(x, mask)
            if len(made) == 3:
                fea_list, mask_list, shape_list = made
            else:
                fea_list, mask_list = made
                shape_list = None
            if not fea_list:
                raise RuntimeError("token UMAP: no selected scale/feature was returned")
            stage = len(fea_list) - 1 if stage_index < 0 else int(stage_index)
            if stage >= len(fea_list):
                raise ValueError(f"token UMAP: stage {stage} not available; model returns {len(fea_list)}")
            fea = fea_list[stage].float().cpu()
            m = mask_list[stage]
            if feature_dim is None:
                feature_dim = int(fea.size(-1))
            if int(fea.size(-1)) != feature_dim:
                raise ValueError("token UMAP: inconsistent feature dimension across batches")
            B, L, D = fea.shape
            if stage_shape is None:
                if shape_list is not None:
                    stage_shape = tuple(int(v) for v in shape_list[stage])
                elif cfg["data"]["input_format"] == "BCHW":
                    if hasattr(base, "_patchGridHW"):
                        stage_shape = tuple(base._patchGridHW(int(x.shape[2]), int(x.shape[3])))
                    else:
                        side = int(math.isqrt(L))
                        stage_shape = (side, L // max(1, side))
                else:
                    stage_shape = (L,)
            ids = batch.get("sample_id", list(range(B)))
            labels = batch.get("y")
            for b in range(B):
                sid = ids[b]
                valid = [True] * L if m is None else m[b].cpu().tolist()
                for t in range(L):
                    if not valid[t]:
                        continue
                    tokens.append(fea[b, t].numpy())
                    token_meta.append({"sample_id": str(sid), "sample_index": int(b),
                                       "token_index": int(t), "stage_shape": stage_shape,
                                       "label": (labels[b].detach().cpu().tolist() if labels is not None else None)})
            if landmarks is None:
                head = _landmark_head(base, stage)
                if not hasattr(head, "LMs"):
                    raise ValueError("token UMAP: LMHead does not expose LMs")
                landmarks = head.LMs.detach().float().cpu().numpy()
                if landmarks.shape[1] != feature_dim:
                    raise ValueError(f"token UMAP: landmark dim {landmarks.shape[1]} != feature dim {feature_dim}")
    if landmarks is None or not tokens:
        raise ValueError("token UMAP: no valid tokens or landmarks extracted")
    stage = len(fea_list) - 1 if stage_index < 0 else int(stage_index)
    return np.asarray(tokens, dtype=np.float32), landmarks, token_meta, feature_dim, stage, stage_shape


def _position_info(meta: Mapping[str, Any], cfg: Mapping[str, Any], base: Any,
                   stage_shape: Sequence[int] | None) -> dict[str, Any]:
    token_index = int(meta["token_index"])
    exp = cfg.get("_experiment", {})
    info = {"token_index": token_index, "position": token_index}
    if cfg["data"]["input_format"] == "BCHW":
        if stage_shape and len(stage_shape) == 2:
            grid_h, grid_w = int(stage_shape[0]), int(stage_shape[1])
        elif hasattr(base, "_patchGridHW"):
            grid_h, grid_w = base._patchGridHW(28, 28)
        else:
            grid_h = grid_w = 1
        row, col = divmod(token_index, max(1, grid_w))
        info.update({"token_row": row, "token_col": col,
                     "feature_row": row, "feature_col": col,
                     "grid_h": grid_h, "grid_w": grid_w,
                     "stage_h": grid_h, "stage_w": grid_w})
        if hasattr(base, "patchSize") and base.patchSize is not None:
            info.update({"patch_row": row, "patch_col": col,
                         "patch_top": row * int(base.patchStride[0]),
                         "patch_left": col * int(base.patchStride[1])})
    else:
        L = int(stage_shape[0]) if stage_shape else int(meta.get("stage_shape", (token_index + 1,))[0])
        info.update({"stage_token_count": L, "feature_index": token_index})
        window_ms = exp.get("window_ms")
        stride_ms = exp.get("stride_ms")
        rate = exp.get("rate_hz")
        if window_ms is not None and stride_ms is not None and rate:
            info["time_start_ms"] = token_index * int(stride_ms)
            info["time_center_ms"] = token_index * int(stride_ms) + int(window_ms) / 2.0
        elif hasattr(base, "strideList") and base.strideList:
            stride_product = 1
            for s in base.strideList[:min(len(base.strideList), int(meta.get("stage_index", 0)) + 1)]:
                stride_product *= int(s)
            info["feature_stride"] = stride_product
            # CNN feature maps are not native ECG windows; this is an index-based
            # position only unless an explicit window/rate config is present.
    return info


def _position_group(info: Mapping[str, Any], mode: str, bins: int, explicit: Sequence[int],
                    cfg: Mapping[str, Any]) -> tuple[int, str]:
    token_index = int(info["token_index"])
    if mode == "exact":
        allowed = {int(v) for v in explicit}
        if allowed and token_index not in allowed:
            return -1, "excluded"
        return token_index, f"T{token_index}"
    bins = max(1, int(bins))
    if cfg["data"]["input_format"] == "BCHW":
        gh, gw = int(info["stage_h"]), int(info["stage_w"])
        bh = max(1, int(math.floor(math.sqrt(bins))))
        bw = max(1, bins // bh)
        rb = min(max(0, bh - 1), int(info["token_row"] * bh / gh))
        cb = min(max(0, bw - 1), int(info["token_col"] * bw / gw))
        gid = rb * bw + cb
        return gid, f"feature region {gid} (rows {rb}, cols {cb})"
    L = int(info.get("stage_token_count") or 0)
    if L <= 0:
        L = int(cfg.get("_experiment", {}).get("num_tokens") or cfg.get("_experiment", {}).get("n_tokens") or 0)
    if L <= 0:
        L = token_index + 1
    gid = min(bins - 1, int(token_index * bins / max(1, L)))
    return gid, f"feature region {gid}"


SAMPLE_PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # orange
    "#009E73",  # green
    "#CC79A7",  # magenta
    "#E69F00",  # amber
    "#56B4E9",  # sky
    "#F0E442",  # yellow
    "#000000",  # black
]


def _blend(base_rgb, white=True, amount=0.5):
    target = np.array([1.0, 1.0, 1.0]) if white else np.array([0.0, 0.0, 0.0])
    return np.clip(np.asarray(base_rgb) * (1 - amount) + target * amount, 0, 1)


def _template(template: str, context: Mapping[str, Any]) -> str:
    try:
        return str(template).format_map(context)
    except KeyError:
        return str(template)


def _sample_label(sample_id: str, cfg: Mapping[str, Any]) -> str | None:
    vis = cfg.get("visualization", {})
    mode = str(vis.get("token_umap_label_mode", "raw_id"))
    if mode == "hidden":
        return None
    if mode == "alias":
        aliases = vis.get("token_umap_sample_alias_map") or {}
        return str(aliases.get(str(sample_id), sample_id))
    return str(sample_id)


def _load_metrics(task_dir: Path, cfg: Mapping[str, Any]):
    vis = cfg.get("visualization", {})
    source = vis.get("token_umap_metrics_source") or ""
    candidates = []
    if source:
        p = Path(source)
        candidates.append(p if p.is_absolute() else task_dir.parent / p)
    candidates.append(task_dir.parent / "evaluation_export/validation_metrics.json")
    candidates.append(task_dir / "evaluation_export/validation_metrics.json")
    metrics = None
    metrics_path = None
    for p in candidates:
        if p.exists():
            metrics = json.loads(p.read_text(encoding="utf-8"))
            metrics_path = str(p)
            break
    curves = []
    curve_source = vis.get("token_umap_metrics_curve_csv") or ""
    if curve_source:
        cp = Path(curve_source)
        if not cp.is_absolute():
            cp = task_dir.parent / cp
        if cp.exists():
            curves = list(csv.DictReader(cp.open(newline="", encoding="utf-8")))
    return metrics, metrics_path, curves


def _finite_xy(value: Any) -> bool:
    return value is not None and np.asarray(value).shape == (2,) and np.isfinite(value).all()


def _trace_edges(series: Sequence[Any], frame_index: int, history_frames: int,
                 alpha_decay: float) -> list[tuple[np.ndarray, np.ndarray, float, int]]:
    """Return adjacent-checkpoint edges only; history_frames counts intervals.

    A missing object breaks the trajectory: no edge is drawn across a gap.
    Alpha is based on the real interval age, not the length of a filtered list.
    """
    edges = []
    start = max(1, int(frame_index) - max(1, int(history_frames)) + 1)
    for end in range(start, int(frame_index) + 1):
        p0, p1 = series[end - 1], series[end]
        if not (_finite_xy(p0) and _finite_xy(p1)):
            continue
        age = int(frame_index) - end
        alpha = min(0.9, max(0.0, float(alpha_decay) ** age))
        edges.append((np.asarray(p0, dtype=float), np.asarray(p1, dtype=float), alpha, age))
    return edges


def _trace_series_from_frames(frames: Sequence[dict], sample_order: Sequence[str],
                              selected_tokens: Sequence[int], selected_landmarks: Sequence[int],
                              per_sample: bool):
    n = len(frames)
    sample_centroids: dict[tuple[str, Any], list[Any]] = {}
    overall_centroids: dict[Any, list[Any]] = {}
    landmark_centroids: dict[Any, list[Any]] = {}
    selected_token_series: dict[tuple[str, Any, int], list[Any]] = {}
    selected_landmark_series: dict[tuple[Any, int], list[Any]] = {}
    selected_tokens = {int(v) for v in selected_tokens}
    selected_landmarks = {int(v) for v in selected_landmarks}

    for fi, frame in enumerate(frames):
        stage = frame["stage"]
        for sid in sample_order:
            key = (str(sid), stage)
            series = sample_centroids.setdefault(key, [None] * n)
            idx = [i for i, m in enumerate(frame["meta"]) if str(m["sample_id"]) == str(sid)]
            if idx:
                series[fi] = np.mean(frame["token_xy"][idx], axis=0)
        overall = overall_centroids.setdefault(stage, [None] * n)
        if len(frame["token_xy"]):
            overall[fi] = np.mean(frame["token_xy"], axis=0)

        for i, m in enumerate(frame["meta"]):
            tid = int(m["token_index"])
            if tid not in selected_tokens:
                continue
            key = (str(m["sample_id"]), stage, tid)
            series = selected_token_series.setdefault(key, [None] * n)
            series[fi] = frame["token_xy"][i]

        landmark_series = landmark_centroids.setdefault(stage, [None] * n)
        if len(frame["landmark_xy"]):
            landmark_series[fi] = np.mean(frame["landmark_xy"], axis=0)
        for i, lid in enumerate(frame["landmark_ids"]):
            lid = int(lid)
            if lid not in selected_landmarks:
                continue
            key = (stage, lid)
            series = selected_landmark_series.setdefault(key, [None] * n)
            series[fi] = frame["landmark_xy"][i]

    return {
        "sample_centroids": sample_centroids,
        "overall_centroids": overall_centroids,
        "landmark_centroids": landmark_centroids,
        "selected_tokens": selected_token_series,
        "selected_landmarks": selected_landmark_series,
        "per_sample": bool(per_sample),
    }
def _draw_metrics(ax, metrics, metrics_path, curves, epoch, cfg: Mapping[str, Any]) -> None:
    vis = cfg.get("visualization", {})
    ax.axis("off")
    mode = str(vis.get("token_umap_metrics_mode", "current_values"))
    fs = float(vis.get("token_umap_metrics_fontsize", 8.0))
    title = "Validation metrics" if mode in {"curves", "both"} and curves else "Best-checkpoint Validation"
    ax.set_title(title, fontsize=fs + 1, loc="left", pad=4)
    if mode in {"current_values", "both"}:
        lines = []
        if metrics:
            for key, label in [("auc", "AUC"), ("mcc", "MCC"), ("f1", "F1"),
                               ("acc", "ACC"), ("loss", "loss")]:
                if vis.get(f"token_umap_metrics_show_{key}", True) and metrics.get(key) is not None:
                    value = metrics.get(key)
                    lines.append(f"{label}: {float(value):.4f}")
        else:
            lines = ["no validation metrics available"]
        ax.text(0.03, 0.90, "\n".join(lines), ha="left", va="top",
                fontsize=fs, transform=ax.transAxes)
        if metrics_path:
            ax.text(0.03, 0.10, "source: recorded Validation metrics\n(fixed best checkpoint; not current epoch)",
                    ha="left", va="bottom", fontsize=max(6.0, fs - 1.0),
                    transform=ax.transAxes)
    if mode in {"curves", "both"} and curves:
        ax.axis("on")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.set_xticks([])
        xs, series = [], {}
        for row in curves:
            try:
                e = int(float(row["epoch"]))
            except (KeyError, ValueError):
                continue
            xs.append(e)
            for key, label in [("val_auc", "AUC"), ("val_mcc", "MCC"),
                               ("val_f1", "F1"), ("val_acc", "ACC")]:
                if row.get(key) not in (None, ""):
                    series.setdefault(label, []).append((e, float(row[key])))
        for label, pts in series.items():
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts],
                        lw=float(vis.get("token_umap_metrics_curve_linewidth", 1.0)),
                        label=label)
        if xs and vis.get("token_umap_metrics_highlight_current_epoch", True):
            ax.axvline(epoch, color=str(vis.get("token_umap_highlight_color", "#0072B2")),
                       lw=1.0, alpha=0.65)
            ax.text(epoch, 0.98, f"epoch {epoch}", fontsize=max(6.0, fs - 1.0),
                    ha="right", va="top")
        if series:
            ax.legend(fontsize=max(6.0, fs - 1.0), frameon=False)
        ax.set_xlabel("epoch", fontsize=max(6.0, fs - 1.0))
    elif mode == "curves":
        ax.text(0.03, 0.60, "no curve CSV available", fontsize=fs, transform=ax.transAxes)


def _colors(meta: list[dict], color_by: str, mode: str, bins: int, explicit: Sequence[int],
            sample_order: list[str], cfg: Mapping[str, Any]) -> tuple[np.ndarray, list[tuple[str, Any]]]:
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    vis = cfg.get("visualization", {})
    sample_palette = vis.get("token_umap_sample_colors") or SAMPLE_PALETTE
    position_palette = vis.get("token_umap_position_palette") or SAMPLE_PALETTE
    gradient_mode = str(vis.get("token_umap_gradient_mode", "lightness"))
    lo = float(vis.get("token_umap_gradient_min", 0.16))
    hi = float(vis.get("token_umap_gradient_max", 0.58))

    sample_index = {sid: i for i, sid in enumerate(sample_order)}
    groups = []
    for m in meta:
        info = m["position_info"]
        group_id, label = _position_group(info, mode, bins, explicit, cfg)
        m["position_group"] = group_id
        m["position_label"] = label
        if group_id >= 0:
            groups.append((group_id, label))

    if color_by == "sample":
        colors = []
        handles = []
        for i, sid in enumerate(sample_order):
            base = np.array(matplotlib.colors.to_rgb(sample_palette[i % len(sample_palette)]))
            label = _sample_label(sid, cfg)
            if label is not None:
                handles.append((label, plt.Line2D([0], [0], marker="o", color="w",
                                                markerfacecolor=base, markersize=7)))
        for m in meta:
            sid = m["sample_id"]
            base = np.array(matplotlib.colors.to_rgb(
                sample_palette[sample_index[sid] % len(sample_palette)]))
            pos = int(m["token_index"])
            total = max(1, len([x for x in meta if x["sample_id"] == sid]))
            frac = pos / max(1, total - 1)
            amount = 0.0 if gradient_mode == "none" else lo + (hi - lo) * frac
            colors.append(_blend(base, white=gradient_mode != "darkness", amount=amount))
        return np.asarray(colors), handles
    # position mode
    unique = sorted({g for g, _ in groups})
    base_by_group = {g: np.array(matplotlib.colors.to_rgb(
        position_palette[i % len(position_palette)])) for i, g in enumerate(unique)}
    colors = []
    for m in meta:
        g = m["position_group"]
        if g < 0:
            colors.append(np.array([0.65, 0.65, 0.65]))
            continue
        shade = float(vis.get("token_umap_gradient_min", 0.15))
        colors.append(_blend(base_by_group[g], white=True, amount=shade))
    handles = []
    for g in unique:
        label = next((lab for gg, lab in groups if gg == g), f"group {g}")
        handles.append((label, plt.Line2D([0], [0], marker="o", color="w",
                                         markerfacecolor=base_by_group[g], markersize=7)))
    return np.asarray(colors), handles


def _token_semantics(config: Mapping[str, Any], base: Any, frames: Sequence[dict]) -> tuple[str, str, str]:
    """Return (semantic label, gradient note, short legend note).

    The label is based on the actual model family and observed position metadata,
    not merely on BLD/BCHW tensor rank.
    """
    model_cfg = config.get("model", {})
    family = str(model_cfg.get("type", "")).lower()
    is_attention = family == "attention"
    input_format = str(config.get("data", {}).get("input_format", ""))
    stage = frames[0]["stage"] if frames else -1
    first_meta = frames[0]["meta"][0] if frames and frames[0]["meta"] else {}
    data_path = str(config.get("data", {}).get("validation_path") or config.get("data", {}).get("train_path") or "")
    has_patch_metadata = first_meta.get("patch_row") is not None
    has_window_metadata = first_meta.get("time_start_ms") is not None
    if is_attention:
        if input_format == "BCHW":
            if has_patch_metadata or hasattr(base, "patchSize") or hasattr(base, "_patchGridHW"):
                return ("Image patch tokens", "Token shade: patch row-major order (image-patch tokens)",
                        "Token shade: patch row-major")
            return ("Encoded image tokens", "Token shade: token order (encoded image tokens)",
                    "Token shade: token order")
        if has_window_metadata or "tokens_" in data_path.lower() or "window" in data_path.lower():
            return ("ECG window tokens", "Token shade: ECG window order",
                    "Token shade: window order")
        return ("Sequence tokens (attention)", "Token shade: token order (attention sequence)",
                "Token shade: token order")
    if input_format == "BLD":
        return (f"Temporal feature positions (CNN stage {stage})",
                "Token shade: earlier → later (CNN stage feature index)",
                "Token shade: earlier→later")
    return (f"Spatial feature-grid positions (CNN stage {stage})",
            "Token shade: spatial row-major (CNN feature-grid order)",
            "Token shade: row-major")


def _panel_layout(vis: Mapping[str, Any]) -> tuple[list[float], list[float] | None, float]:
    """Compute panel boxes from one stable figure coordinate system.

    The metrics panel position and width/height ratios are consumed here, not
    merely copied into metadata. The legend strip is reserved only when the
    legend is enabled, included and placed outside the main axes.
    """
    left = float(vis.get("token_umap_margin_left", 0.08))
    right = 1.0 - float(vis.get("token_umap_margin_right", 0.10))
    bottom = float(vis.get("token_umap_margin_bottom", 0.10))
    top = 1.0 - float(vis.get("token_umap_margin_top", 0.12))
    legend_outside = bool(vis.get("token_umap_legend_outside_axes", True))
    legend_included = bool(vis.get("token_umap_legend_enabled", True) and
                           vis.get("token_umap_layout_include_legend_panel", True))
    legend_reserved = 0.20 if legend_included and legend_outside else 0.0
    metrics_enabled = bool(vis.get("token_umap_metrics_enabled", False) and
                           vis.get("token_umap_layout_include_metrics_panel", False))
    metrics_position = str(vis.get("token_umap_metrics_panel_position", "auto"))
    layout_mode = str(vis.get("token_umap_layout_mode", "single"))
    if metrics_position == "auto":
        metrics_position = "side" if layout_mode == "umap_plus_side" else "bottom"
    avail_w = max(0.30, right - left)
    avail_h = max(0.30, top - bottom)
    progress_style = str(vis.get("token_umap_progress_style", "bar"))
    top_progress_text = bool(
        str(vis.get("token_umap_progress_position", "top")) != "bottom"
        and progress_style in {"text", "both"}
        and vis.get("token_umap_progress_enabled", True)
        and vis.get("token_umap_layout_include_progress_panel", True)
    )
    header_offset = 0.04 if top_progress_text else 0.0
    metrics_pos = None
    if metrics_enabled and metrics_position == "side":
        metrics_w = max(0.10, float(vis.get("token_umap_metrics_panel_width_ratio", 0.28)) * avail_w)
        main_w = max(0.20, avail_w - legend_reserved - metrics_w - 0.02)
        main_h = max(0.20, avail_h - 0.12 - header_offset)
        main_pos = [left, bottom + 0.06, main_w, main_h]
        metrics_pos = [left + main_w + legend_reserved + 0.02, bottom + 0.05,
                       metrics_w, max(0.15, avail_h - 0.16)]
    elif metrics_enabled:
        metrics_h = max(0.10, float(vis.get("token_umap_metrics_panel_height_ratio", 0.20)) * avail_h)
        main_w = max(0.20, avail_w - legend_reserved)
        main_h = max(0.20, avail_h - metrics_h - 0.12 - header_offset)
        main_pos = [left, bottom + metrics_h + 0.12, main_w, main_h]
        metrics_pos = [left, bottom + 0.02, main_w, metrics_h]
    else:
        main_w = max(0.20, avail_w - legend_reserved)
        main_h = max(0.20, avail_h - 0.06 - header_offset)
        main_pos = [left, bottom + 0.05, main_w, main_h]
    return main_pos, metrics_pos, legend_reserved


def run_token_umap(*, model, bundle, config: Mapping[str, Any], output_dir: Path,
                   weights_path: Path, task_dir: Path, split: str,
                   checkpoint_dir: str | None = None, max_checkpoints: int | None = None,
                   sample_count: int = 12, sample_seed: int = 42,
                   sample_indices: Sequence[int] = (), color_by: str = "sample",
                   position_mode: str = "region", position_bins: int = 8,
                   position_indices: Sequence[int] = (), stage_index: int = -1,
                   projection_reference: str = "final", max_tokens: int = 5000,
                   max_landmarks: int = 512, progress_enabled: bool = True,
                   video: bool = False, gif: bool = False, fps: float = 6.0,
                   ffmpeg_path: str = "ffmpeg"):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import umap

    dataset = _select_dataset(bundle, split)
    indices = _sample_indices(dataset, sample_count, sample_seed, sample_indices)
    subset = Subset(dataset, indices)
    sample_order = [str(dataset[i]["sample_id"]) for i in indices]

    vis_initial = config.get("visualization", {})
    if max_checkpoints is None:
        movie_max = int(vis_initial.get("token_umap_movie_max_frames", 0) or 0)
        if movie_max:
            max_checkpoints = movie_max
    checkpoints = _list_checkpoints(
        task_dir, weights_path, checkpoint_dir, max_checkpoints,
        str(vis_initial.get("token_umap_movie_frame_selection_strategy", "even")),
    )
    progress = Progress(len(checkpoints), enabled=progress_enabled)
    frames = []
    meta_template = None
    base = _model_base(model)
    device = next(base.parameters()).device
    from common.training.runtime import configure_precision
    precision = configure_precision(config, device)

    try:
        for ci, ckpt in enumerate(checkpoints):
            progress.update("extracting token features", ci, ckpt.name)
            payload = torch.load(ckpt, map_location="cpu", weights_only=False)
            state = payload.get("model_state_dict", payload)
            base.load_state_dict(state, strict=True)
            base.eval()
            tokens, landmarks, meta, d, actual_stage, stage_shape = _extract_one_checkpoint(
                base, subset, config, device, precision, stage_index)
            if meta_template is None:
                meta_template = meta
            # attach stable position metadata once
            for m in meta:
                m["stage_index"] = actual_stage
                m["position_info"] = _position_info(m, config, base, stage_shape)
                m["checkpoint_id"] = ckpt.stem
                m["checkpoint_epoch"] = _checkpoint_epoch(ckpt, payload)
                m["checkpoint_sha256"] = _sha256(ckpt)
            frames.append({"checkpoint": ckpt, "epoch": _checkpoint_epoch(ckpt, payload),
                           "tokens": tokens, "landmarks": landmarks, "meta": meta,
                           "feature_dim": d, "stage": actual_stage,
                           "stage_shape": stage_shape, "sha256": _sha256(ckpt)})
            progress.update("extracting token features", ci + 1, ckpt.name)
    except Exception as exc:
        progress.finish(False, str(exc))
        raise

    # Fit one UMAP on a fixed reference set. Landmarks are transformed, never separately fitted.
    progress.update("fitting UMAP", len(frames), "reference")
    ref = frames[0] if projection_reference == "first" else frames[-1]
    if projection_reference == "pooled":
        # Balanced per-checkpoint sampling, not a global token-pool sample.
        per_frame = max(1, max_tokens // max(1, len(frames)))
        parts = []
        rng = np.random.RandomState(sample_seed)
        for f in frames:
            t = f["tokens"]
            if len(t) > per_frame:
                keep = np.sort(rng.choice(len(t), per_frame, replace=False))
                t = t[keep]
            parts.append(t)
        ref_tokens = np.concatenate(parts, axis=0)
        if len(ref_tokens) > max_tokens:
            ref_tokens = ref_tokens[:max_tokens]
    else:
        ref_tokens = ref["tokens"]
    if len(ref_tokens) < 2:
        raise ValueError("token UMAP: reference set has fewer than two tokens")
    reducer = umap.UMAP(
        n_neighbors=min(30, max(2, len(ref_tokens) - 1)),
        min_dist=float(config.get("visualization", {}).get("token_umap_min_dist", 0.01)),
        metric="euclidean",
        random_state=int(config.get("visualization", {}).get("token_umap_random_state", sample_seed)),
    )
    reducer.fit(ref_tokens)
    progress.update("transforming tokens", len(frames), "reference")
    for f in frames:
        if len(f["tokens"]) > max_tokens:
            rng = np.random.RandomState(sample_seed)
            keep = np.sort(rng.choice(len(f["tokens"]), max_tokens, replace=False))
            f["tokens"] = f["tokens"][keep]
            f["meta"] = [f["meta"][i] for i in keep]
        f["token_xy"] = reducer.transform(f["tokens"])
        lm = f["landmarks"][:max_landmarks]
        f["landmark_xy"] = reducer.transform(lm)
        f["landmark_ids"] = list(range(len(lm)))

    # Stable token/sample metadata and colors.
    if meta_template is not None:
        meta_template = frames[0]["meta"]
        if color_by == "position" and position_mode == "exact" and position_indices:
            allowed = {int(v) for v in position_indices}
            meta_template = [m for m in meta_template if int(m["token_index"]) in allowed]
            for f in frames:
                keep = [i for i, m in enumerate(f["meta"]) if int(m["token_index"]) in allowed]
                f["meta"] = [f["meta"][i] for i in keep]
                f["tokens"] = f["tokens"][keep]
                f["token_xy"] = f["token_xy"][keep]
        if config["data"]["input_format"] == "BCHW":
            # Position fields were derived from the selected stage's real
            # feature-map shape; do not assume ViT patch attributes for CNN.
            pass
    colors, handles = _colors(meta_template, color_by, position_mode, position_bins,
                              position_indices, sample_order, config)
    groups_by_token = {int(m["token_index"]): (m.get("position_group"), m.get("position_label"))
                       for m in meta_template}
    for f in frames:
        for m in f["meta"]:
            m["position_group"], m["position_label"] = groups_by_token.get(
                int(m["token_index"]), (-1, "excluded"))

    # Fixed axes over every frame (unless explicitly disabled).
    vis = config.get("visualization", {})
    all_xy = np.concatenate([np.concatenate([f["token_xy"], f["landmark_xy"]], axis=0) for f in frames], axis=0)
    xmin, ymin = all_xy.min(axis=0)
    xmax, ymax = all_xy.max(axis=0)
    pad_frac = float(vis.get("token_umap_axes_padding", 0.06))
    padx = max(pad_frac * (xmax - xmin), 0.03)
    pady = max(pad_frac * (ymax - ymin), 0.03)
    xlim_cfg = vis.get("token_umap_xlim")
    ylim_cfg = vis.get("token_umap_ylim")
    fixed_xlim = (float(xlim_cfg[0]), float(xlim_cfg[1])) if xlim_cfg else (float(xmin - padx), float(xmax + padx))
    fixed_ylim = (float(ylim_cfg[0]), float(ylim_cfg[1])) if ylim_cfg else (float(ymin - pady), float(ymax + pady))
    max_epoch = max((int(f["epoch"]) for f in frames if f["epoch"] is not None), default=0)
    model_label = task_dir.parent.name if task_dir.name == "model" else task_dir.name
    token_semantics, gradient_note, gradient_legend = _token_semantics(config, base, frames)

    # Optional validation metrics panel. Only recorded validation metrics are used.
    metrics, metrics_path, curves = _load_metrics(task_dir, config) if vis.get("token_umap_metrics_enabled", False) else (None, None, [])

    # Optional trace history. This is a visual trajectory of token clusters,
    # not a claim about optimisation dynamics beyond the recorded checkpoints.
    trace_enabled = bool(vis.get("token_umap_trace_enabled", False))
    trace_mode = str(vis.get("token_umap_trace_mode", "none"))
    if trace_enabled and trace_mode == "none":
        trace_mode = "token_centroid"
    trace_series = None
    if trace_enabled:
        trace_series = _trace_series_from_frames(
            frames,
            sample_order,
            vis.get("token_umap_trace_selected_token_indices", []),
            vis.get("token_umap_trace_selected_landmark_indices", []),
            bool(vis.get("token_umap_trace_per_sample", True)),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = []
    frame_rows, token_rows, landmark_rows = [], [], []
    fig_w = float(vis.get("token_umap_figure_width", 9.6))
    fig_h = float(vis.get("token_umap_figure_height", 6.4))
    background = str(vis.get("token_umap_background", "#ffffff"))
    dpi = float(vis.get("token_umap_dpi", 220))
    main_pos, metrics_pos, legend_reserved = _panel_layout(vis)
    layout_mode = str(vis.get("token_umap_layout_mode", "single"))
    left = float(vis.get("token_umap_margin_left", 0.08))
    right = 1.0 - float(vis.get("token_umap_margin_right", 0.10))
    bottom = float(vis.get("token_umap_margin_bottom", 0.10))
    top = 1.0 - float(vis.get("token_umap_margin_top", 0.12))
    metrics_enabled = bool(vis.get("token_umap_metrics_enabled", False) and
                           vis.get("token_umap_layout_include_metrics_panel", False))

    for fi, f in enumerate(frames):
        cid = f["checkpoint"].stem
        progress.update("rendering", len(frames), cid)
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor=background)
        if vis.get("token_umap_constrained_layout", False):
            try:
                fig.set_layout_engine("constrained")
            except Exception:
                pass
        ax = fig.add_axes(main_pos)
        metrics_ax = fig.add_axes(metrics_pos) if metrics_pos else None

        # Trace lines are drawn behind the current token cloud.
        # Every edge joins the same identity in adjacent frames only.
        if trace_enabled and trace_series is not None:
            hist = int(vis.get("token_umap_trace_history_frames", 2))
            decay = float(vis.get("token_umap_trace_alpha_decay", 0.55))
            lw = float(vis.get("token_umap_trace_linewidth", 1.0))
            palette = vis.get("token_umap_sample_colors") or SAMPLE_PALETTE
            color_mode = str(vis.get("token_umap_trace_color_mode", "sample"))
            per_sample = bool(vis.get("token_umap_trace_per_sample", True))
            stage_now = f["stage"]

            if trace_mode in {"token_centroid", "both", "all"}:
                if per_sample:
                    for sid in sample_order:
                        series = trace_series["sample_centroids"].get((str(sid), stage_now))
                        if series is None:
                            continue
                        base = np.array(matplotlib.colors.to_rgb(palette[sample_order.index(sid) % len(palette)]))
                        trace_color = base if color_mode == "sample" else np.array([0.35, 0.35, 0.35])
                        for p0, p1, alpha, _age in _trace_edges(series, fi, hist, decay):
                            ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                                    color=trace_color, lw=lw, alpha=alpha, zorder=1)
                        current = series[fi]
                        if vis.get("token_umap_trace_show_current_marker", True) and _finite_xy(current):
                            ax.scatter(current[0], current[1], s=18, c=[trace_color],
                                       edgecolors="white", linewidths=0.5, zorder=3)
                else:
                    series = trace_series["overall_centroids"].get(stage_now)
                    if series is not None:
                        for p0, p1, alpha, _age in _trace_edges(series, fi, hist, decay):
                            ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                                    color="#555555", lw=lw, alpha=alpha, zorder=1)
                        current = series[fi]
                        if vis.get("token_umap_trace_show_current_marker", True) and _finite_xy(current):
                            ax.scatter(current[0], current[1], s=18, c=["#555555"],
                                       edgecolors="white", linewidths=0.5, zorder=3)

            if trace_mode in {"landmark_centroid", "both", "all"}:
                series = trace_series["landmark_centroids"].get(stage_now)
                if series is not None:
                    for p0, p1, alpha, _age in _trace_edges(series, fi, hist, decay):
                        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                                color="#333333", lw=lw, alpha=alpha, zorder=1)
                    current = series[fi]
                    if vis.get("token_umap_trace_show_current_marker", True) and _finite_xy(current):
                        ax.scatter(current[0], current[1], s=22, marker=str(vis.get("token_umap_landmark_marker", "^")),
                                   c=["#333333"], edgecolors="white", linewidths=0.5, zorder=3)

            if trace_mode in {"selected_points", "all"}:
                for key, series in trace_series["selected_tokens"].items():
                    sid, trace_stage, _tid = key
                    if trace_stage != stage_now:
                        continue
                    base = np.array(matplotlib.colors.to_rgb(palette[sample_order.index(sid) % len(palette)]))
                    trace_color = base if color_mode == "sample" else np.array([0.35, 0.35, 0.35])
                    for p0, p1, alpha, _age in _trace_edges(series, fi, hist, decay):
                        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                                color=trace_color, lw=lw, alpha=alpha, zorder=1)
                    current = series[fi]
                    if vis.get("token_umap_trace_show_current_marker", True) and _finite_xy(current):
                        ax.scatter(current[0], current[1], s=16, c=[trace_color],
                                   edgecolors="white", linewidths=0.5, zorder=3)
                for key, series in trace_series["selected_landmarks"].items():
                    trace_stage, _lid = key
                    if trace_stage != stage_now:
                        continue
                    for p0, p1, alpha, _age in _trace_edges(series, fi, hist, decay):
                        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                                color="#222222", lw=lw, alpha=alpha, zorder=1)
                    current = series[fi]
                    if vis.get("token_umap_trace_show_current_marker", True) and _finite_xy(current):
                        ax.scatter(current[0], current[1], s=20, marker=str(vis.get("token_umap_landmark_marker", "^")),
                                   c=["#222222"], edgecolors="white", linewidths=0.5, zorder=3)

        token_size = float(vis.get("token_umap_token_size", vis.get("token_umap_point_size", 3.0)))
        old_point_size = float(vis.get("token_umap_point_size", 3.0))
        if token_size == 3.0 and old_point_size != 3.0:
            token_size = old_point_size
        token_alpha = float(vis.get("token_umap_token_alpha", vis.get("token_umap_sample_alpha", 0.82)))
        old_sample_alpha = float(vis.get("token_umap_sample_alpha", 0.82))
        if token_alpha == 0.82 and old_sample_alpha != 0.82:
            token_alpha = old_sample_alpha
        ax.scatter(f["token_xy"][:, 0], f["token_xy"][:, 1], c=colors,
                   s=token_size, alpha=token_alpha,
                   edgecolors=str(vis.get("token_umap_token_edgecolor", "none")),
                   linewidths=float(vis.get("token_umap_token_linewidth", 0.0)), zorder=2)
        marker = str(vis.get("token_umap_landmark_marker", "^"))
        lm_size = float(vis.get("token_umap_landmark_size", 22.0))
        lm_alpha = float(vis.get("token_umap_landmark_alpha", 1.0))
        ax.scatter(f["landmark_xy"][:, 0], f["landmark_xy"][:, 1],
                   marker=marker, c=str(vis.get("token_umap_landmark_color", "#111111")),
                   s=lm_size, alpha=lm_alpha,
                   edgecolors=str(vis.get("token_umap_landmark_edgecolor", "#ffffff")),
                   linewidths=0.65, zorder=4)
        if vis.get("token_umap_landmark_show_ids", False) and len(f["landmark_ids"]) <= 64:
            for lid, xy in zip(f["landmark_ids"], f["landmark_xy"]):
                ax.text(float(xy[0]), float(xy[1]), str(lid), fontsize=5.5,
                        ha="left", va="bottom", color="#222222", zorder=5)

        if vis.get("token_umap_fixed_limits", True):
            ax.set_xlim(*fixed_xlim)
            ax.set_ylim(*fixed_ylim)
        else:
            ax.set_xlim(float(f["token_xy"][:, 0].min() - padx), float(f["token_xy"][:, 0].max() + padx))
            ax.set_ylim(float(f["token_xy"][:, 1].min() - pady), float(f["token_xy"][:, 1].max() + pady))
        if vis.get("token_umap_equal_aspect", False):
            ax.set_aspect("equal", adjustable="datalim")
        if vis.get("token_umap_grid", False) or float(vis.get("token_umap_background_grid_alpha", 0.0)) > 0:
            alpha_grid = float(vis.get("token_umap_background_grid_alpha", 0.0))
            ax.grid(True, alpha=alpha_grid if alpha_grid > 0 else 0.25)
        if not vis.get("token_umap_show_spines", True):
            for spine in ax.spines.values():
                spine.set_visible(False)
        if not vis.get("token_umap_show_ticks", True):
            ax.set_xticks([])
            ax.set_yticks([])
        if vis.get("token_umap_hide_axes", False):
            ax.axis("off")
        else:
            ax.set_xlabel(str(vis.get("token_umap_axes_xlabel", "UMAP 1")),
                          fontsize=float(vis.get("token_umap_axes_fontsize", 10.0)))
            ax.set_ylabel(str(vis.get("token_umap_axes_ylabel", "UMAP 2")),
                          fontsize=float(vis.get("token_umap_axes_fontsize", 10.0)))
            ax.tick_params(labelsize=float(vis.get("token_umap_tick_fontsize", 9.0)),
                           labelrotation=float(vis.get("token_umap_tick_rotation", 0.0)))

        epoch = int(f["epoch"]) if f["epoch"] is not None else 0
        stage_label = "last selected scale" if stage_index < 0 else f"stage {f['stage']}"
        context = {
            "dataset": str(config["task"].get("name", "")),
            "model": model_label,
            "epoch": epoch,
            "max_epoch": max_epoch,
            "stage": f["stage"],
            "stage_label": stage_label,
            "split": split,
            "color_by": color_by,
            "reference": projection_reference,
            "n_landmarks": len(f["landmark_ids"]),
            "n_samples": len(sample_order),
            "checkpoint": cid,
            "gradient_note": gradient_note,
            "token_semantics": token_semantics,
        }
        if vis.get("token_umap_title_enabled", True):
            title = _template(vis.get("token_umap_title_template",
                                      "Token–Landmark UMAP | {model} | epoch {epoch} / {max_epoch}"), context)
            loc = str(vis.get("token_umap_title_location", "center"))
            tx = {"left": left + 0.02, "right": right - 0.02, "center": 0.5}.get(loc, 0.5)
            fig.text(tx, 0.965, title, ha=loc if loc in {"left", "right"} else "center", va="top",
                     fontsize=float(vis.get("token_umap_title_fontsize", 12.0)),
                     fontweight=str(vis.get("token_umap_title_fontweight", "normal")))
        progress_text_enabled = bool(
            progress_enabled
            and vis.get("token_umap_progress_enabled", True)
            and vis.get("token_umap_layout_include_progress_panel", True)
            and str(vis.get("token_umap_progress_position", "top")) != "bottom"
            and str(vis.get("token_umap_progress_style", "bar")) in {"text", "both"}
        )
        subtitle_y = 0.930 if progress_text_enabled and vis.get("token_umap_subtitle_enabled", True) else 0.950
        if vis.get("token_umap_footer_enabled", True):
            footer = _template(vis.get("token_umap_footer_template",
                                       "{gradient_note} | UMAP geometry is visual, not weighted cosine/RBF score"), context)
            fig.text(0.5, 0.025, footer, ha="center", va="bottom",
                     fontsize=float(vis.get("token_umap_footer_fontsize", 7.5)))

        # Epoch progress indicator based on real epoch, not frame index.
        progress_frac = max(0.0, min(1.0, epoch / max_epoch)) if max_epoch else 0.0
        if progress_enabled and vis.get("token_umap_layout_include_progress_panel", True) and vis.get("token_umap_progress_enabled", True) and (not (video or gif) or vis.get("token_umap_movie_progress_bar", True)):
            style = str(vis.get("token_umap_progress_style", "both"))
            pos = str(vis.get("token_umap_progress_position", "top"))
            top_text = pos != "bottom" and style in {"text", "both"}
            y = (0.870 if top_text else 0.885) if pos != "bottom" else 0.055
            x = left
            w = max(0.15, (right - left) * 0.82)
            if style in {"bar", "both"}:
                fig.add_artist(plt.Rectangle((x, y), w, float(vis.get("token_umap_progress_bar_height", 0.010)),
                                             transform=fig.transFigure,
                                             color=str(vis.get("token_umap_progress_bar_background", "#e6e6e6")), zorder=5))
                fig.add_artist(plt.Rectangle((x, y), w * progress_frac,
                                             float(vis.get("token_umap_progress_bar_height", 0.010)),
                                             transform=fig.transFigure,
                                             color=str(vis.get("token_umap_progress_bar_color", "#0072B2")), zorder=6))
            if style in {"text", "both"}:
                parts = [f"epoch {epoch} / {max_epoch}"]
                if vis.get("token_umap_progress_show_epoch_fraction", True):
                    parts.append(f"{100 * progress_frac:.1f}%")
                if vis.get("token_umap_progress_show_reference", True):
                    parts.append(f"reference: {projection_reference}")
                fig.text(x + w / 2, y + 0.037, " | ".join(parts), ha="center", va="top",
                         fontsize=7.0)

        # Legend assembly, including optional style/metric annotation blocks.
        legend_blocks = {}
        if vis.get("token_umap_legend_show_sample_identity", True) and handles:
            legend_blocks["sample"] = (handles, "Samples" if color_by == "sample" else "Position groups")
        lm_label_mode = str(vis.get("token_umap_landmark_label_mode", "raw_id"))
        if vis.get("token_umap_legend_show_landmarks", True) and lm_label_mode != "hidden":
            lm_label = (f"Learned landmarks (M={len(f['landmark_ids'])})"
                        if vis.get("token_umap_landmark_show_count", True)
                        else "Learned landmarks")
            lm_handle = plt.Line2D([0], [0], marker=marker, color="w",
                                   markerfacecolor=str(vis.get("token_umap_landmark_color", "#111111")),
                                   markeredgecolor=str(vis.get("token_umap_landmark_edgecolor", "#ffffff")),
                                   markersize=8, label=lm_label)
            legend_blocks["landmark"] = ([(lm_label, lm_handle)], "Landmarks")
        if vis.get("token_umap_legend_show_token_gradient", True):
            g_handle = plt.Line2D([0], [0], color=str(vis.get("token_umap_highlight_color", "#0072B2")),
                                  lw=2, label=gradient_legend)
            legend_blocks["gradient"] = ([(gradient_legend, g_handle)], "Token shade")
        if vis.get("token_umap_legend_show_group_description", True):
            desc = str(vis.get("token_umap_position_description") or
                       f"color by {color_by}; position {position_mode}")
            h = plt.Line2D([0], [0], linestyle="none", marker=None, color="none", label=desc)
            legend_blocks["description"] = ([(desc, h)], None)
        if vis.get("token_umap_legend_show_metric_info", False) and metrics:
            metric_bits = [f"{k.upper()} {metrics[k]:.3f}" for k in ("auc", "mcc", "f1", "acc")
                           if metrics.get(k) is not None]
            text = "Validation: " + ", ".join(metric_bits)
            h = plt.Line2D([0], [0], linestyle="none", marker=None, color="none", label=text)
            legend_blocks["metric"] = ([(text, h)], None)

        if legend_blocks and vis.get("token_umap_legend_enabled", True) and vis.get("token_umap_layout_include_legend_panel", True):
            order = list(vis.get("token_umap_legend_order", ["sample", "landmark", "gradient"]))
            for key in legend_blocks:
                if key not in order:
                    order.append(key)
            chosen = [k for k in order if k in legend_blocks]
            legend_handles = []
            legend_labels = []
            for k in chosen:
                block, _title = legend_blocks[k]
                for label, handle in block:
                    legend_handles.append(handle)
                    legend_labels.append(label)
            scale = float(vis.get("token_umap_legend_marker_scale", 1.0))
            for h in legend_handles:
                try:
                    h.set_markersize(8 * scale)
                except Exception:
                    pass
            outside = bool(vis.get("token_umap_legend_outside_axes", True))
            anchor = vis.get("token_umap_legend_box_anchor", [1.02, 0.55])
            anchor = tuple(float(v) for v in anchor) if anchor else (1.02, 0.55)
            legend_title = "Samples" if color_by == "sample" else "Position groups"
            leg_kwargs = {
                "loc": str(vis.get("token_umap_legend_location", "center left")),
                "fontsize": float(vis.get("token_umap_legend_fontsize", 8.0)),
                "frameon": bool(vis.get("token_umap_legend_frameon", False)),
                "ncol": int(vis.get("token_umap_legend_ncol", 1)),
                "title": legend_title,
                "title_fontsize": float(vis.get("token_umap_legend_title_fontsize", 9.0)),
            }
            if outside:
                leg_kwargs["bbox_to_anchor"] = anchor
            ax.legend(legend_handles, legend_labels, **leg_kwargs)

        if metrics_enabled and metrics_ax is not None:
            metrics_ax.clear()
            _draw_metrics(metrics_ax, metrics, metrics_path, curves, epoch, config)

        if vis.get("token_umap_tight_layout", False):
            try:
                fig.tight_layout()
            except Exception:
                pass

        ext = "png" if (video or gif) else str(vis.get("token_umap_format", "png")).lstrip(".")
        path = output_dir / f"token_umap_{cid}.{ext}"
        fig.savefig(path, dpi=dpi, transparent=bool(vis.get("token_umap_save_transparent", False)))
        if vis.get("token_umap_close_after_save", True):
            plt.close(fig)
        image_paths.append(str(path))
        frame_rows.append({"checkpoint_id": cid, "epoch": f["epoch"],
                           "epoch_progress": round(max(0.0, min(1.0, epoch / max_epoch)) if max_epoch else 0.0, 6),
                           "n_tokens": len(f["tokens"]), "n_landmarks": len(f["landmark_ids"]),
                           "feature_dim": f["feature_dim"], "stage": f["stage"],
                           "stage_shape": str(f["stage_shape"]), "sha256": f["sha256"],
                           "layout_mode": layout_mode,
                           "metrics_enabled": metrics_enabled,
                           "trace_mode": trace_mode if trace_enabled else "none"})
        for row_meta, xy in zip(f["meta"], f["token_xy"]):
            pos = row_meta.get("position_info", {})
            token_rows.append({
                "checkpoint_id": cid, "checkpoint_epoch": f["epoch"],
                "sample_id": row_meta["sample_id"], "token_index": row_meta["token_index"],
                "position": pos.get("position"),
                "token_row": pos.get("token_row"),
                "token_col": pos.get("token_col"),
                "feature_row": pos.get("feature_row"),
                "feature_col": pos.get("feature_col"),
                "patch_row": pos.get("patch_row"),
                "patch_col": pos.get("patch_col"),
                "time_start_ms": pos.get("time_start_ms"),
                "time_center_ms": pos.get("time_center_ms"),
                "stage_h": pos.get("stage_h"),
                "stage_w": pos.get("stage_w"),
                "stage_token_count": pos.get("stage_token_count"),
                "feature_stride": pos.get("feature_stride"),
                "position_group": row_meta.get("position_group"),
                "position_label": row_meta.get("position_label"),
                "umap1": float(xy[0]), "umap2": float(xy[1]),
            })
        for lid, xy in zip(f["landmark_ids"], f["landmark_xy"]):
            landmark_rows.append({"checkpoint_id": cid, "landmark_id": lid,
                                  "umap1": float(xy[0]), "umap2": float(xy[1])})

    # machine-readable tables
    def write_csv(path, fields, rows):
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    write_csv(output_dir / "token_umap_frames.csv",
              ["checkpoint_id", "epoch", "epoch_progress", "n_tokens", "n_landmarks",
               "feature_dim", "stage", "stage_shape", "sha256", "layout_mode",
               "metrics_enabled", "trace_mode"], frame_rows)
    write_csv(output_dir / "token_umap_tokens.csv",
              ["checkpoint_id", "checkpoint_epoch", "sample_id", "token_index", "position",
               "token_row", "token_col", "feature_row", "feature_col",
               "patch_row", "patch_col", "time_start_ms", "time_center_ms",
               "stage_h", "stage_w", "stage_token_count", "feature_stride",
               "position_group", "position_label", "umap1", "umap2"], token_rows)
    write_csv(output_dir / "token_umap_landmarks.csv",
              ["checkpoint_id", "landmark_id", "umap1", "umap2"], landmark_rows)

    video_path = None
    gif_path = None
    if video or gif:
        ffmpeg = shutil.which(ffmpeg_path)
        if not ffmpeg:
            raise RuntimeError(f"token UMAP video requested but ffmpeg not found: {ffmpeg_path}")
        progress.update("encoding video", len(frames), "frames")
        if video and len(frames) > 1:
            from common.visualization.rendering import create_umap_video
            video_path = create_umap_video(
                str(output_dir),
                output_name="token_umap_training.mp4",
                fps=float(fps),
                frame_prefix="token_umap_epoch_",
                codec=str(vis.get("token_umap_movie_codec", "libx264")),
                crf=int(vis.get("token_umap_movie_crf", 18)),
                ffmpeg_path=ffmpeg_path,
            )
            if video_path is None:
                raise RuntimeError("token UMAP MP4 generation failed")
        if gif and len(frames) > 1:
            frame_dir = output_dir
            gif_path = frame_dir / "token_umap_training.gif"
            gif_width = int(vis.get("token_umap_movie_gif_scale", 960))
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-framerate", str(float(fps)), "-pattern_type", "glob",
                "-i", str(frame_dir / "token_umap_epoch_*.png"),
                "-vf", f"scale={gif_width}:-1:flags=lanczos",
                "-loop", "0", str(gif_path),
            ]
            try:
                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as exc:
                print(f"Token UMAP GIF generation failed: {exc}", flush=True)
                gif_path = None

    # First / middle / last static frames are copied for quick review.
    frame_examples = {}
    example_ext = "png" if (video or gif) else str(vis.get("token_umap_format", "png")).lstrip(".")
    if image_paths:
        choices = [("first", 0), ("middle", len(image_paths) // 2), ("last", len(image_paths) - 1)]
        for label, index in choices:
            src = Path(image_paths[index])
            dst = output_dir / f"token_umap_{label}.{example_ext}"
            if src != dst:
                shutil.copy2(src, dst)
            frame_examples[label] = str(dst)

    if vis.get("token_umap_movie_cleanup_intermediate_frames", False) and (video or gif):
        for p in output_dir.glob("token_umap_epoch_*.png"):
            if p.name not in {Path(v).name for v in frame_examples.values()}:
                p.unlink(missing_ok=True)

    model_cfg = config.get("model", {})
    model_family = str(model_cfg.get("type", "")).lower()
    branch = model_cfg.get(model_family) or model_cfg.get("attention") or model_cfg.get("cnn") or {}
    presentation_fields = {
        key: vis.get(key) for key in [
            "token_umap_layout_mode", "token_umap_figure_width", "token_umap_figure_height",
            "token_umap_background", "token_umap_title_template", "token_umap_subtitle_template",
            "token_umap_footer_template", "token_umap_legend_enabled", "token_umap_legend_location",
            "token_umap_legend_outside_axes", "token_umap_legend_ncol",
            "token_umap_legend_show_sample_identity", "token_umap_legend_show_landmarks",
            "token_umap_legend_show_token_gradient", "token_umap_legend_show_metric_info",
            "token_umap_metrics_enabled", "token_umap_metrics_mode",
            "token_umap_metrics_panel_position", "token_umap_metrics_panel_width_ratio",
            "token_umap_metrics_panel_height_ratio",
            "token_umap_trace_enabled", "token_umap_trace_mode",
            "token_umap_trace_history_frames", "token_umap_trace_alpha_decay",
            "token_umap_progress_enabled", "token_umap_progress_style",
            "token_umap_movie_codec", "token_umap_movie_crf",
        ]
    }
    metadata = {
        "mode": "token_landmark_umap",
        "task": config["task"],
        "dataset": config["task"].get("name"),
        "model_label": model_label,
        "split": split,
        "sample_ids": sample_order,
        "n_samples": len(sample_order),
        "n_tokens": len(frames[-1]["meta"]),
        "n_landmarks": len(frames[-1]["landmarks"]),
        "feature_dim": frames[-1]["feature_dim"],
        "feature_extraction": "_makeScales -> projector -> LandMark head input",
        "stage_index": frames[-1]["stage"],
        "stage_label": "last selected scale" if stage_index < 0 else f"stage {frames[-1]['stage']}",
        "stage_shape": list(frames[-1]["stage_shape"]),
        "gradient_note": gradient_note,
        "gradient_legend": gradient_legend,
        "token_semantics": token_semantics,
        "model_family": model_family,
        "max_epoch": max_epoch,
        "readout": branch.get("readout"),
        "use_all_layers": branch.get("use_all_layers"),
        "share_landmark_head": branch.get("share_landmark_head"),
        "checkpoints": [{"checkpoint_id": f["checkpoint"].stem, "epoch": f["epoch"],
                         "sha256": f["sha256"]} for f in frames],
        "frame_order": [{"checkpoint_id": f["checkpoint"].stem, "epoch": f["epoch"]}
                        for f in frames],
        "projection_reference": projection_reference,
        "reference_checkpoint": (
            None if projection_reference == "pooled" else
            (frames[0] if projection_reference == "first" else frames[-1])["checkpoint"].stem
        ) if len(frames) else None,
        "axis_limits": {"x": [float(fixed_xlim[0]), float(fixed_xlim[1])],
                        "y": [float(fixed_ylim[0]), float(fixed_ylim[1])]},
        "color_by": color_by,
        "sample_color_order": sample_order if color_by == "sample" else None,
        "position_mode": position_mode,
        "position_bins": int(position_bins),
        "position_indices": list(position_indices),
        "sample_seed": int(sample_seed),
        "max_tokens": int(max_tokens),
        "max_landmarks": int(max_landmarks),
        "video_fps": float(fps),
        "layout_mode": layout_mode,
        "metrics_enabled": metrics_enabled,
        "metrics_source": metrics_path,
        "metrics": metrics if metrics else None,
        "metrics_mode": str(vis.get("token_umap_metrics_mode", "current_values")),
        "metrics_scope": (
            "curves" if curves else
            ("best_checkpoint_validation" if metrics_path else "unavailable")
        ),
        "metrics_definition": {
            key: metrics.get(key) for key in
            ("split", "positive_class", "averaging", "loss_definition", "threshold")
        } if metrics else None,
        "metrics_current_epoch": False,
        "metrics_note": "Fixed best-checkpoint Validation metrics; not per-frame performance.",
        "trace_enabled": trace_enabled,
        "trace_mode": trace_mode if trace_enabled else "none",
        "trace_identity": {"token": ["sample_id", "stage", "token_index"],
                           "landmark": ["stage", "landmark_id"]},
        "trace_history_frames": int(vis.get("token_umap_trace_history_frames", 2)) if trace_enabled else None,
        "trace_history_definition": "number of adjacent checkpoint intervals, not array slice length",
        "trace_alpha_decay": float(vis.get("token_umap_trace_alpha_decay", 0.55)) if trace_enabled else None,
        "trace_selected_token_indices": list(vis.get("token_umap_trace_selected_token_indices", [])) if trace_enabled else [],
        "trace_selected_landmark_indices": list(vis.get("token_umap_trace_selected_landmark_indices", [])) if trace_enabled else [],
        "panel_boxes": {"main": [float(v) for v in main_pos],
                        "metrics": [float(v) for v in metrics_pos] if metrics_pos else None},
        "metrics_panel_position": str(vis.get("token_umap_metrics_panel_position", "auto")),
        "metrics_panel_width_ratio": float(vis.get("token_umap_metrics_panel_width_ratio", 0.28)),
        "metrics_panel_height_ratio": float(vis.get("token_umap_metrics_panel_height_ratio", 0.20)),
        "presentation": presentation_fields,
        "umap": {"implementation": "umap.UMAP", "metric": "euclidean",
                 "min_dist": float(config.get("visualization", {}).get("token_umap_min_dist", 0.01)),
                 "n_neighbors": min(30, max(2, len(ref_tokens) - 1)),
                 "random_state": int(config.get("visualization", {}).get("token_umap_random_state", sample_seed))},
        "outputs": {"images": [
                        str(Path(v)) for v in frame_examples.values()
                    ] if vis.get("token_umap_movie_cleanup_intermediate_frames", False) and (video or gif) else image_paths,
                    "video": str(video_path) if video_path is not None else None,
                    "gif": str(gif_path) if gif_path is not None else None,
                    "frame_examples": frame_examples,
                    "tokens_csv": str(output_dir / "token_umap_tokens.csv"),
                    "landmarks_csv": str(output_dir / "token_umap_landmarks.csv"),
                    "frames_csv": str(output_dir / "token_umap_frames.csv")},
        "limitations": [
            "UMAP geometry is a 2-D visualization, not the original weighted cosine/RBF score.",
            "Landmarks are shown as raw LMs; no class-specific semantics are asserted.",
            "Different stages/scales are not merged; one selected stage is projected.",
            "Token labels are inferred from the model family and observed position metadata; neutral labels are used when the source is uncertain.",
            "For CNN feature maps, token positions are stage feature-grid/time indices; they are not native ViT patches or ECG windows.",
            "If only a final checkpoint exists, this is a static projection, not a training trajectory.",
            "Trace edges join the same (sample, stage, token) or (stage, landmark) identity across adjacent recorded checkpoints only; missing frames break the trajectory.",
            "Metrics shown in the panel are fixed best-checkpoint Validation metrics unless an explicit per-epoch curve CSV is supplied; they are not current-frame performance.",
            "Trace and metrics annotations are presentation aids; they do not change predictions, scores or checkpoint contents.",
        ],
    }
    (output_dir / "token_umap_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    progress.finish(True, f"wrote {len(image_paths)} frame(s)")
    print(f"Token–Landmark UMAP saved: {output_dir}")
    return metadata
