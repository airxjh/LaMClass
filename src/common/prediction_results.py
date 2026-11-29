#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Shared classification metrics and prediction-result serialization.

Responsibilities
----------------
- Calculate scores with the recorded label order and threshold.
- Export standard validation/test JSON with notes only for affected metrics.
"""

from __future__ import annotations

from common.cli_help import t as _project_message
import math
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, matthews_corrcoef, roc_auc_score


def score_predictions(target, probability, label_names, *, multilabel=False,
                      threshold=0.5, positive_class=None):
    """Calculate scores without choosing thresholds or fitting data.

    For multi-label targets, mcc_per_label follows label_names and evaluates
    each binary column across samples. It is None for single-label tasks;
    constant truth/prediction columns retain the existing undefined policy.
    """
    y = np.asarray(target)
    p = np.asarray(probability, dtype=np.float64)
    names = [str(v) for v in label_names]
    n, count = len(y), len(names)
    if not n or p.shape != (n, count) or not np.isfinite(p).all():
        raise ValueError(_project_message('project_check_005'))
    if np.any(p < 0) or np.any(p > 1):
        raise ValueError(_project_message('project_check_006'))
    if multilabel:
        if y.shape != p.shape or not np.isin(y, [0, 1]).all():
            raise ValueError(_project_message('project_check_008'))
        if not 0 <= float(threshold) <= 1:
            raise ValueError(_project_message('project_check_009'))
        truth = y.astype(bool)
        prediction = p >= float(threshold)
        tp = (prediction & truth).sum(0)
        fp = (prediction & ~truth).sum(0)
        tn = (~prediction & ~truth).sum(0)
        fn = (~prediction & truth).sum(0)
        cm = None
        acc = float((prediction == truth).mean())
        mcc_per_label = [float(matthews_corrcoef(y[:, i], prediction[:, i]))
                         if len(np.unique(y[:, i])) == 2 and len(np.unique(prediction[:, i])) == 2
                         else None for i in range(count)]
        valid = [v for v in mcc_per_label if v is not None]
        mcc = float(np.mean(valid)) if valid else None
    else:
        y = y.reshape(-1)
        if len(y) != n or not np.isin(y, np.arange(count)).all():
            raise ValueError(_project_message('project_check_010'))
        sums = p.sum(1, keepdims=True)
        if np.any(sums <= 0):
            raise ValueError(_project_message('project_check_011'))
        p = p / sums
        prediction = p.argmax(1)
        cm = confusion_matrix(y, prediction, labels=list(range(count)))
        tp = np.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        tn = n - tp - fp - fn
        acc = float(accuracy_score(y, prediction))
        mcc = float(matthews_corrcoef(y, prediction)) if len(np.unique(y)) >= 2 else None
        mcc_per_label = None

    def divide(a, b):
        return float(a / b) if b else None

    per_class = []
    for i, name in enumerate(names):
        truth_i = y[:, i] if multilabel else y == i
        auc = float(roc_auc_score(truth_i, p[:, i])) if len(np.unique(truth_i)) == 2 else None
        per_class.append(dict(class_id=i, label=name, P=int(tp[i] + fn[i]),
            N=int(tn[i] + fp[i]), TP=int(tp[i]), FP=int(fp[i]), TN=int(tn[i]), FN=int(fn[i]),
            precision=divide(tp[i], tp[i] + fp[i]) or 0.0,
            recall=divide(tp[i], tp[i] + fn[i]) or 0.0,
            specificity=divide(tn[i], tn[i] + fp[i]),
            f1=divide(2 * tp[i], 2 * tp[i] + fp[i] + fn[i]) or 0.0, auc=auc))

    def macro(key):
        values = [row[key] for row in per_class if row[key] is not None]
        return float(np.mean(values)) if len(values) == count else None

    binary = count == 2 and not multilabel and positive_class is not None
    if binary and (not isinstance(positive_class, (int, np.integer)) or not 0 <= positive_class < count):
        raise ValueError(_project_message('project_check_007'))
    selected = per_class[int(positive_class)] if binary else None
    result = dict(n_samples=n, acc=acc, mcc=mcc,
        auc=selected['auc'] if binary else macro('auc'),
        **{key: selected[key] if binary else macro(key)
           for key in ['precision', 'recall', 'specificity', 'f1']},
        positive_class=names[int(positive_class)] if binary else 'one_vs_rest_each_label',
        averaging='binary_report_positive' if binary else 'per_label_macro' if multilabel else 'multiclass_macro',
        threshold=float(threshold) if multilabel else None,
        single_true_class=not multilabel and len(np.unique(y)) == 1,
        per_class=per_class, confusion_matrix=cm.tolist() if cm is not None else None,
        mcc_per_label=mcc_per_label)
    if result['single_true_class']:
        for key in ['mcc', 'auc', 'precision', 'recall', 'specificity', 'f1']:
            result[key] = None
    notes = metric_notes(result)
    if notes: result["metric_notes"] = notes
    return result


def normalize_results(metrics, *, split='test', label_order=None, loss=None,
                      loss_definition=None, loss_ce=None, loss_reg=None):
    """Return the standard prediction metric fields."""
    def finite(value):
        if value is None:
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    if split not in {'test', 'validation'}:
        raise ValueError(_project_message('project_check_004'))
    names = label_order if label_order is not None else metrics.get('label_order')
    if names is None:
        names = [row['label'] for row in metrics.get('per_class', [])]
    result = {key: finite(metrics.get(key)) for key in
              ['acc', 'mcc', 'auc', 'precision', 'recall', 'specificity', 'f1']}
    result = dict(n_samples=int(metrics['n_samples']),
        loss=finite(loss if loss is not None else metrics.get('loss')),
        loss_definition=loss_definition if loss_definition is not None else metrics.get('loss_definition'),
        loss_ce=finite(loss_ce if loss_ce is not None else metrics.get('loss_ce')),
        loss_reg=finite(loss_reg if loss_reg is not None else metrics.get('loss_reg')), **result)
    result.update(positive_class=metrics.get('positive_class'), averaging=metrics.get('averaging'),
        threshold=finite(metrics.get('threshold')), single_true_class=bool(metrics.get('single_true_class', False)),
        per_class=[{key: row.get(key) for key in
                    ['class_id', 'label', 'P', 'N', 'TP', 'FP', 'TN', 'FN', 'precision', 'recall', 'specificity', 'f1', 'auc']}
                   for row in metrics.get('per_class', [])],
        confusion_matrix=metrics.get('confusion_matrix'), mcc_per_label=metrics.get('mcc_per_label'),
        label_order=[str(v) for v in names],
        split=split)
    notes = metric_notes(result)
    if notes: result["metric_notes"] = notes
    return result


def write_prediction_results(directory, results):
    """Use one atomic serializer and one destination for every prediction engine."""
    from pathlib import Path
    from common.configuration import write_json
    from common.output_paths import evaluation_metric_name
    return write_json(Path(directory) / evaluation_metric_name(results['split']), results)

def metric_notes(metrics):
    """Describe only undefined scores and zero-denominator fallback values."""
    notes = {}
    if metrics.get('single_true_class'):
        notes['overall'] = 'Only one true class; MCC, AUC, precision, recall, specificity and F1 are reported as null.'
    for row in metrics.get('per_class', []):
        affected = {}
        if not row.get('TP',0)+row.get('FP',0): affected['precision']='No predicted positives; reported as 0.'
        if not row.get('P',0): affected['recall']='No true positives in this class; reported as 0.'
        if not 2*row.get('TP',0)+row.get('FP',0)+row.get('FN',0): affected['f1']='No true or predicted positives; reported as 0.'
        if not row.get('N',0): affected['specificity']='No negative samples; undefined.'
        if row.get('auc') is None: affected['auc']='Both positive and negative samples are required.'
        if affected: notes[str(row.get('label',row.get('class_id')))] = affected
    if metrics.get('mcc_per_label') is not None and any(v is None for v in metrics['mcc_per_label']):
        notes['mcc']='Labels with constant truth or predictions have undefined MCC and are excluded from the mean.'
    return notes
