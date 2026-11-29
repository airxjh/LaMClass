#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Saved Random Forest prediction for the GSE211146 example.

Responsibilities
----------------
- Load the native estimator from its parameter/weight PT pair.
- Check input alignment and export the requested validation or test metrics.
"""

from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.output_paths import evaluation_split_output
import hashlib
import io
import json
import pickle


def evaluate_existing(task_dir, *, test_file, output_dir, split='test', device='auto'):
    import joblib
    import numpy as np
    import torch
    from common.configuration import load_model_parameters, write_json, register_pickle_modules
    from common.datasets import dataset_process as dataset_processing
    from common.output_paths import resolve_output_directory, print_output_paths
    from common.prediction_results import score_predictions, normalize_results, write_prediction_results
    register_pickle_modules(dataset_processing)
    from common.execution_device import select_device
    select_device(device, supports_accelerators=False)
    task = Path(task_dir).resolve()
    parameters = load_model_parameters(task / 'paraDict.pt')
    if parameters.get('engine') != 'random_forest':
        raise ValueError('The parameter PT is not registered as a Random Forest model')
    state = torch.load(task / 'bestStatDict.pt', map_location='cpu', weights_only=False)
    if not isinstance(state, dict) or 'forest_joblib_bytes' not in state or 'label_order' not in state:
        raise ValueError('Random Forest weight PT must contain forest_joblib_bytes and label_order')
    forest = joblib.load(io.BytesIO(state['forest_joblib_bytes']))
    labels = [str(v) for v in state['label_order']]
    with Path(test_file).open('rb') as stream:
        dataset = dataset_processing.load_dataset(stream.name)
    metadata = parameters.get('evaluation_metadata', {})
    expected = metadata.get('feature_names_sha256')
    actual = hashlib.sha256(json.dumps(list(map(str, dataset.featureNames)), ensure_ascii=False).encode()).hexdigest()
    if expected and actual != expected:
        raise ValueError('Input feature names/order differ from the Random Forest training input')
    target = metadata.get('target', parameters['task_config'].get('target'))
    if target and getattr(dataset, 'labelColName', None) != target:
        raise ValueError('Input target differs from the Random Forest training target')
    dataset_processing.align_classification_labels(dataset, dict(enumerate(labels)))
    x = np.asarray(dataset.x, dtype=np.float32)
    if x.shape[1] != forest.n_features_in_:
        raise ValueError('Input feature count differs from the Random Forest training input')
    raw = forest.predict_proba(x)
    if isinstance(raw, list):
        raise ValueError('The registered Random Forest branch expects a single-label classifier')
    classes = np.asarray(forest.classes_)
    if not np.isin(classes, np.arange(len(labels))).all():
        raise ValueError('Stored Random Forest classes do not match the registered label indices')
    probability = np.zeros((len(x), len(labels)), dtype=np.float64)
    probability[:, classes.astype(int)] = raw
    positive = metadata.get('report_positive_class_id', labels.index('malignant') if 'malignant' in labels else None)
    metrics = score_predictions(np.asarray(dataset.y), probability, labels, positive_class=positive)
    # Random Forest training has no neural loss; retain the same explicit log-loss definition as its experiment outputs.
    from sklearn.metrics import log_loss
    loss = log_loss(np.asarray(dataset.y), probability, labels=list(range(len(labels))))
    result = normalize_results(metrics, split=split, label_order=labels, loss=loss, loss_definition='multiclass_log_loss')
    result_dir = resolve_output_directory(evaluation_split_output(task, output_dir, split), [split + '_metrics.json'], stage='predict', forbidden_roots=[task])
    write_prediction_results(result_dir, result)
    print('Random Forest prediction device: cpu; model backend: sklearn', flush=True)
    print({key: result[key] for key in ['acc', 'mcc', 'auc', 'precision', 'recall', 'specificity', 'f1']}, flush=True)
    print_output_paths([result_dir])
    return result


def main(argv=None):
    import argparse
    from common.cli_help import project_directory, set_language
    from common.configuration import load_model_parameters
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-dir', required=True)
    parser.add_argument('--test-file')
    parser.add_argument('--data-root', help='Directory containing the prepared fold subdirectories')
    parser.add_argument('--evaluation-output', '--output-dir', dest='output_dir', required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='test')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--lang', choices=('en', 'cn'), default='en')
    parser.add_argument('--yes', action='store_true')
    args = parser.parse_args(argv)
    set_language(args.lang)
    with project_directory():
        config = load_model_parameters(Path(args.task_dir) / 'paraDict.pt')['task_config']
        data_dir = Path(args.data_root) / Path(config['data_dir']).name if args.data_root else Path(config['data_dir'])
        source = args.test_file or str(data_dir / ('val.pt' if args.split == 'validation' else 'test.pt'))
        evaluate_existing(args.task_dir, test_file=source, output_dir=args.output_dir,
                          split=args.split, device=args.device)
    return 0


if __name__ == '__main__':
    from common.configuration import entry
    raise SystemExit(entry(main))
