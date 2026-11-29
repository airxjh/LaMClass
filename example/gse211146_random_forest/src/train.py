#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Random Forest training for the GSE211146 example.

Responsibilities
----------------
- Fit the configured classifier using the recorded data and label order.
- Save the parameter/weight PT pair and validation/test metric exports.
"""

from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import io
import pickle
import json
import hashlib


def run_training(config, *, assume_yes=False, overrides=(), device=None):
    import joblib
    import numpy as np
    import torch
    from sklearn.ensemble import RandomForestClassifier
    from common.configuration import assignments, save_model_parameters, register_pickle_modules
    from common.datasets import dataset_process as dataset_processing
    from common.execution_device import select_device
    from common.output_paths import resolve_output_directory
    from predict import evaluate_existing
    cfg=dict(config)
    for key, value in assignments(overrides):
        if key not in {'outputDir', 'data_dir', 'device'}:
            raise ValueError('Random Forest overrides support outputDir, data_dir and device; edit parameters in the JSON')
        cfg[key]=value
    select_device(device or cfg.get('device','auto'), supports_accelerators=False)
    if not assume_yes and input('Train the configured Random Forest on CPU? [y/N] ').lower()!='y':
        return None
    root=Path(cfg['data_dir']); labels=list(cfg['label_order'])
    for name in ('train.pt','val.pt','test.pt'):
        if not (root/name).is_file():raise FileNotFoundError(root/name)
    out=resolve_output_directory(cfg['outputDir'], ['paraDict.pt','bestStatDict.pt'], stage='train')
    register_pickle_modules(dataset_processing)
    with (root/'train.pt').open('rb') as f:data=dataset_processing.load_dataset(f.name)
    dataset_processing.align_classification_labels(data,dict(enumerate(labels)))
    if data.labelColName!=cfg['target']:raise ValueError('Training target differs from JSON')
    features=list(map(str,data.featureNames))
    if len(features)!=cfg['feature_count']:raise ValueError('Training feature count differs from JSON')
    forest=RandomForestClassifier(**cfg['parameters'])
    forest.fit(np.asarray(data.x,dtype=np.float32),np.asarray(data.y))
    del data
    blob=io.BytesIO();joblib.dump(forest,blob)
    cfg['testFile']=(root/'test.pt').as_posix()
    save_model_parameters(out/'paraDict.pt',cfg,forest.get_params(),engine='random_forest',evaluation_metadata={
        'target':cfg['target'], 'feature_names_sha256':hashlib.sha256(json.dumps(features,ensure_ascii=False).encode()).hexdigest()})
    torch.save({'forest_joblib_bytes':blob.getvalue(),'label_order':labels},out/'bestStatDict.pt')
    for split,name in [('validation','val.pt'),('test','test.pt')]:
        evaluate_existing(out,test_file=root/name,output_dir=out.parent/'evaluation_export',split=split,device='cpu')
    return out


def main(argv=None):
    import argparse
    from common.cli_help import project_directory, set_language
    from common.configuration import read_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-root', help='Directory containing the prepared fold subdirectories')
    parser.add_argument('--set', dest='overrides', nargs='*', default=[])
    parser.add_argument('--device', default='auto')
    parser.add_argument('--lang', choices=('en', 'cn'), default='en')
    parser.add_argument('--yes', action='store_true')
    args = parser.parse_args(argv)
    set_language(args.lang)
    with project_directory():
        config = read_json(args.config)
        if args.data_root:
            config['data_dir'] = str(Path(args.data_root) / Path(config['data_dir']).name)
        run_training(config, assume_yes=args.yes,
                     overrides=args.overrides, device=args.device)
    return 0


if __name__ == '__main__':
    from common.configuration import entry
    raise SystemExit(entry(main))
