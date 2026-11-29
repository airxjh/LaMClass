#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Dataset decoding, preprocessing, splitting and PT export.

Responsibilities
----------------
- Retain the CSV Dataset contract and its sequential split behavior.
- Prepare BF, BLD and BCHW arrays, images and sequences with aligned labels and masks.
"""

from common.cli_help import t as _translate
import torch
import pickle
import copy
import numpy as np
import os
import pandas as pd
import argparse
import json
import tempfile
from pathlib import Path
from common.cli_help import relative_path, t as _t
import csv
from contextlib import contextmanager
from common.cli_help import PROJECT_ROOT


# ==========================
# Shared constants
# ==========================
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

# ==========================
# Sample identifiers and output naming
# ==========================
def get_default_output_dir():
    return str(PROJECT_ROOT / 'runs' / 'data')

def load_index_file(filepath):

    if not filepath: return None

    final_indices = []
    seen = {}

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)

            for row_idx, row in enumerate(reader):
                current_row_num = row_idx + 1

                if not row or not row[0].strip():
                    raise ValueError(_t("err_idx_empty").format(current_row_num))

                first_col = row[0].strip()

                try:
                    val = int(first_col)
                except ValueError:
                    raise ValueError(_t("err_idx_non_numeric").format(current_row_num, first_col))

                if val in seen:
                    seen[val].append(current_row_num)
                else:
                    seen[val] = [current_row_num]

                final_indices.append(val)

        duplicates = {k: v for k, v in seen.items() if len(v) > 1}
        if duplicates:
            error_msgs = []
            for val, rows in duplicates.items():
                rows_str = ", ".join(map(str, rows[:10]))
                if len(rows) > 10: rows_str += "..."
                error_msgs.append(_t("err_idx_duplicate_detail").format(val, rows_str))

            raise ValueError(_t("err_idx_duplicate_title") + "\n   " + "\n   ".join(error_msgs))

    except Exception as e:
        raise e

    return final_indices

def addOutputPath(output_file, outputFileNum, Inpath, output_dir=None):
    output = []
    output_dir = output_dir if output_dir else get_default_output_dir()
    for i in range(outputFileNum):
        if i < len(output_file) and output_file[i] and output_file[i].strip():
            base, _ = os.path.splitext(output_file[i])
            filename = base + '.pt'
        else:
            filename = Inpath + '.pt' if outputFileNum == 1 else f"{Inpath}_{i}.pt"
        output.append(os.path.join(output_dir, filename))
    return output

def InSplit(arg, convert_to_float=False):
    if not arg: return []
    items = arg.split(',')
    if convert_to_float: return [float(x) for x in items]
    return items



# ==========================
# CSV dataset contract and sequential splitting
# ==========================
class Dataset(torch.utils.data.Dataset):
    """CSV feature/label storage with filtering, label mapping and sequential splitting."""

    def __init__(self, fIn, modelType='cls', labelColName='target', excludeFile=None, colConflictChoice=None, rowConflictChoice=None, translator=None, applyLog1p=False):
        rawData = read_table(fIn)
        self.removed_row_indices = []

        self.global_ids = np.arange(len(rawData))

        rawData = self._apply_filtering_logic(rawData, excludeFile, colConflictChoice, rowConflictChoice, labelColName, translator)

        self.labelColName = labelColName
        self.modelType = modelType
        self.isUsedIdx = False
        self.featureNames = [col for col in rawData.columns if col != labelColName]
        
        self.y = rawData.loc[:, labelColName].to_numpy()

        needs_encoding = self.modelType == 'cls' and self.y.dtype.kind in 'OSU'
        if self.modelType == 'cls' and not needs_encoding:
            if not np.isfinite(self.y).all():
                raise ValueError(_translate('matrix_data_invalid_labels'))
            values = np.unique(self.y)
            needs_encoding = not np.array_equal(values, np.arange(len(values)))
        if needs_encoding:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            labels = self.y.astype(str) if self.y.dtype.kind in 'OSU' else self.y
            self.y = le.fit_transform(labels)
            self.label_mapping = {int(i): value.item() if isinstance(value, np.generic) else value
                                  for i, value in enumerate(le.classes_)}
            notice = translator('matrix_data_labels_encoded') if translator else _translate('matrix_data_labels_encoded')
            print(notice.format(self.label_mapping))
        elif self.modelType == 'cls':
            # Keep original values even when no encoding is needed. A separately
            # converted split may contain only an unseen zero-valued class.
            self.label_mapping = {int(value): value.item() if isinstance(value, np.generic) else value
                                  for value in np.unique(self.y)}

        self.x = rawData.drop(labelColName, axis=1).to_numpy()
        
        if applyLog1p:
            from common.data_compute import log1p_nonnegative
            self.x = log1p_nonnegative(self.x)
            notice = translator('matrix_data_log1p_applied') if translator else _translate('matrix_data_log1p_applied')
            print(notice)
        self.applyLog1p = applyLog1p

    # ==========================
    # Optional Row and Column Filtering
    # ==========================
    def _apply_filtering_logic(self, df, excludeFile, colConflictChoice, rowConflictChoice, labelColName, translator=None):
        if not excludeFile or not os.path.exists(excludeFile):
            return df
        ex_df = self._load_exclude_config(excludeFile)
        if ex_df is None:
            return df
        filters = self._prepare_filter_sets(df, ex_df, labelColName, translator, colConflictChoice, rowConflictChoice)
        df = self._execute_column_filtering(df, filters, labelColName)
        df = self._execute_row_filtering(df, filters)
        return df

    def _load_exclude_config(self, excludeFile):
        for enc in ['utf-8', 'utf-8-sig', 'gb18030']:
            try: return pd.read_csv(excludeFile, encoding=enc)
            except: continue
        return None

    def _prepare_filter_sets(self, df, ex_df, labelColName, translator, colConflictChoice, rowConflictChoice):
        _t = lambda key: translator(key) if translator else key
        total_rows = len(df)
        
        def get_set(col_name, is_int=False):
            if col_name not in ex_df.columns: return set()
            data = ex_df[col_name].dropna().unique()
            return set(data.astype(int)) if is_int else set(data)

        actual = {
            'ex_cols': {c for c in get_set('exclude_columns') if c in df.columns and c != labelColName},
            'in_cols': {c for c in get_set('include_columns') if c in df.columns},
            'ex_rows': {r for r in get_set('exclude_rows', True) if r in df.index},
            'in_rows': {r for r in get_set('include_rows', True) if r in df.index}
        }
        return actual

    def _execute_column_filtering(self, df, filters, labelColName):
        if filters['in_cols']:
            target_cols = [column for column in df.columns
                           if column in filters['in_cols'] or column == labelColName]
            df = df[target_cols].copy()
        if filters['ex_cols']:
            existing_ex = [c for c in filters['ex_cols'] if c in df.columns]
            df.drop(columns=existing_ex, inplace=True)
        return df

    def _execute_row_filtering(self, df, filters):
        final_remove = set(filters['ex_rows'])
        if filters['in_rows']:
            not_in_keep = set(df.index) - filters['in_rows']
            final_remove.update(not_in_keep)

        if final_remove:
            self.removed_row_indices = sorted(list(final_remove & set(df.index)))
            self.global_ids = np.delete(self.global_ids, self.removed_row_indices)
            df.drop(index=self.removed_row_indices, inplace=True)
            df.reset_index(drop=True, inplace=True)
        return df

    # ==========================
    # Dataset Splitting and Sample Access
    # ==========================
    def splitForVal(self, valScale=0.3, shuffleIdx=None):
        if valScale < 1:
            valScale = int(float(len(self.y)) * valScale)
            valScale = max([1, valScale])

        if not np.isfinite(valScale) or int(valScale) != valScale:
            raise ValueError(_translate('data_tensor_invalid_scale'))
        valScale = int(valScale)

        if not self.isUsedIdx:
            if shuffleIdx is None:
                idxs = np.arange(len(self.y))
                np.random.shuffle(idxs)
            else:
                idxs = shuffleIdx
                self.x = self.x[idxs]
                self.y = self.y[idxs]
                self.global_ids = self.global_ids[idxs]
                self.isUsedIdx = True
                idxs = np.arange(len(self.y))
        else:
            idxs = np.arange(len(self.y))

        valObj = copy.deepcopy(self)
        idx_tr = idxs[valScale:]
        idx_va = idxs[:valScale]

        self.x = self.x[idx_tr, :]
        self.y = self.y[idx_tr]
        self.global_ids = self.global_ids[idx_tr]

        valObj.x = valObj.x[idx_va, :]
        valObj.y = valObj.y[idx_va]
        valObj.global_ids = valObj.global_ids[idx_va]

        return valObj, shuffleIdx

    def __getitem__(self, index):
        x_core = torch.tensor(self.x[index, :], dtype=torch.float)
        g_id = torch.tensor([self.global_ids[index]], dtype=torch.float)
        
        x_combined = torch.cat([x_core, g_id], dim=0)

        if self.modelType == 'cls':
            return x_combined, torch.tensor(self.y[index], dtype=torch.long)
        else:
            return x_combined, torch.tensor(self.y[index], dtype=torch.float)

    def __len__(self):
        return len(self.y)

    # ==========================
    # User-Facing Dataset Statistics
    # ==========================
    def printLabelStat(self, title=None, translator=None):
        if title is None: print('*'*10)
        else: print(('*'*5 + '%s' + '*'*5) % (title))
        if self.modelType == 'cls':
            for l in np.unique(self.y):
                print(l, np.sum(self.y == l))
        else:
            notice = translator('matrix_data_regression_label_count') if translator else _translate('matrix_data_regression_label_count')
            print(notice.format(len(self.y)))
        print('*'*10)



# ==========================
# Source readers
# ==========================



def read_table(source, **options):
    """Read a local table or an explicitly selected local archive member."""
    if isinstance(source, pd.DataFrame):
        return source.copy(deep=False)
    suffixes = Path(str(getattr(source, 'name', source))).suffixes
    if suffixes and suffixes[-1].lower() == '.parquet':
        with open_local(source, 'rb') as stream:
            return pd.read_parquet(stream, **options)
    options.setdefault('sep', '\t' if '.tsv' in suffixes else ',')
    if suffixes and suffixes[-1].lower() == '.gz':
        options.setdefault('compression', 'gzip')
    with open_local(source, 'rb') as stream:
        return pd.read_csv(stream, **options)


@contextmanager
def open_local(source, mode='rb'):
    """Open local data only, keeping archive members inside their source root."""
    if hasattr(source, 'read') and not isinstance(source, ZipMember):
        yield source
        return
    if isinstance(source, ZipMember):
        with source.open(mode) as stream:
            yield stream
        return
    source = Path(source).expanduser()
    with source.open(mode) as stream:
        yield stream


class LocalArchive:
    """Read-only ZIP source with validated member paths and an optional prefix."""

    def __init__(self, archive, prefix=''):
        import stat
        import zipfile
        self.archive = Path(archive).expanduser().resolve()
        self.bundle = zipfile.ZipFile(self.archive)
        self.prefix = ''
        self.members = {}
        self._members = {}
        seen = set()
        try:
            for info in self.bundle.infolist():
                name = info.filename.rstrip('/')
                validate_relative_name(name)
                if stat.S_ISLNK(info.external_attr >> 16) or name.casefold() in seen:
                    raise ValueError(_t('data_source_archive_invalid', path=name))
                seen.add(name.casefold())
                if not info.is_dir():
                    self._members[name] = info
            self.set_prefix(prefix)
        except BaseException:
            self.close()
            raise

    def set_prefix(self, prefix):
        prefix = str(prefix).rstrip('/')
        if prefix:
            validate_relative_name(prefix)
            prefix += '/'
        self.prefix = prefix
        self.members = {name[len(prefix):]: info for name, info in self._members.items()
                        if name.startswith(prefix)}

    def __truediv__(self, name):
        return ZipMember(self, str(name))

    def __str__(self):
        return relative_path(self.archive) + '!/' + self.prefix.rstrip('/')

    @property
    def closed(self):
        return self.bundle.fp is None

    def close(self):
        self.bundle.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ZipMember:
    """A local ZIP member exposing the read-only operations used by readers."""

    def __init__(self, source, name):
        validate_relative_name(name)
        self.source, self.relative_name = source, name

    @property
    def suffix(self):
        return Path(self.relative_name).suffix

    @property
    def name(self):
        return Path(self.relative_name).name

    @property
    def parent(self):
        parent = Path(self.relative_name).parent.as_posix()
        return self.source if parent == '.' else ZipMember(self.source, parent)

    def __truediv__(self, name):
        return ZipMember(self.source, self.relative_name + '/' + str(name))

    def __str__(self):
        return str(self.source.archive) + '!/' + self.source.prefix + self.relative_name

    def with_suffix(self, suffix):
        return ZipMember(self.source, Path(self.relative_name).with_suffix(suffix).as_posix())

    def is_file(self):
        return self.relative_name in self.source.members

    def stat(self):
        from types import SimpleNamespace
        return SimpleNamespace(st_size=self.source.members[self.relative_name].file_size)

    @contextmanager
    def open(self, mode='r', encoding=None, errors=None):
        import io
        if mode not in {'r', 'rt', 'rb'}:
            raise ValueError(_t('data_source_archive_readonly'))
        with self.source.bundle.open(self.source.members[self.relative_name]) as binary:
            if mode == 'rb':
                yield binary
            else:
                with io.TextIOWrapper(binary, encoding=encoding, errors=errors) as stream:
                    yield stream

    def read_bytes(self):
        with self.open('rb') as stream:
            return stream.read()

    def read_text(self, encoding='utf-8', errors=None):
        with self.open('r', encoding=encoding, errors=errors) as stream:
            return stream.read()


def validate_relative_name(name):
    parts = str(name).split('/')
    if (not name or any(part in {'', '.', '..'} for part in parts)
            or '\\' in name or ':' in name or str(name).startswith('/')):
        raise ValueError(_t('data_tensor_path_outside', path=name))


def source_member(root, name):
    """Resolve a file within a local directory or archive without path escapes."""
    validate_relative_name(str(name))
    if isinstance(root, LocalArchive):
        return root / name
    return _safe_child(Path(root), name)


def read_source(source, *, fields=None, **table_options):
    """Decode supported local files without assuming their label or split meaning.

    NPZ fields can be selected without loading the other arrays. WFDB support
    covers single-file, interleaved format-16 records with header calibration.
    """
    if not isinstance(source, ZipMember):
        source = Path(source).expanduser().resolve()
    suffix = source.suffix.lower()
    if suffix in {'.csv', '.tsv', '.parquet'} or str(source).lower().endswith(('.csv.gz', '.tsv.gz')):
        return read_table(source, **table_options)
    if suffix in {'.hea', '.dat'} or (not suffix and source.with_suffix('.hea').is_file()):
        return read_wfdb_record(source)
    if suffix in {'.h5', '.hdf5', '.mat'}:
        import h5py
        with open_local(source, 'rb') as stream:
            matlab = suffix == '.mat'
            try:
                handle = h5py.File(stream, 'r')
            except OSError:
                handle = None
            if handle is not None:
                stream.seek(0)
                values = {}
                with handle:
                    def visit(name, obj):
                        if not isinstance(obj, h5py.Dataset) or (fields and name not in fields):
                            return
                        value = obj[()]
                        if matlab and value.dtype.kind == 'O':
                            raise ValueError(_t('data_tensor_matlab_numeric'))
                        if matlab and 'MATLAB_class' in obj.attrs and value.ndim >= 2:
                            value = value.transpose(tuple(reversed(range(value.ndim))))
                        if value.dtype.kind in 'SO':
                            value = obj.asstr()[()]
                        values[name] = value
                    handle.visititems(visit)
                return values
            if not matlab:
                raise ValueError(_t('data_source_invalid', path=source))
            stream.seek(0)
            from scipy.io import loadmat
            return {k: v for k, v in loadmat(stream, variable_names=fields).items() if not k.startswith('__')}
    if suffix in {'.npy', '.npz'}:
        with open_local(source, 'rb') as stream:
            array = np.load(stream, allow_pickle=False)
            if isinstance(array, np.lib.npyio.NpzFile):
                with array:
                    return {key: array[key] for key in (fields or array.files)}
            return array
    if suffix in {'.json', '.jsonl'}:
        with open_local(source, 'rb') as stream:
            return json.load(stream) if suffix == '.json' else [json.loads(line) for line in stream if line.strip()]
    if suffix in {'.pt', '.pth', '.pkl', '.pickle'}:
        from common.configuration import register_pickle_modules
        import sys
        register_pickle_modules(sys.modules[__name__])
        with open_local(source, 'rb') as stream:
            if suffix in {'.pt', '.pth'}:
                try:
                    return torch.load(stream, map_location='cpu', weights_only=False)
                except RuntimeError as exc:
                    if 'Invalid magic number' not in str(exc):
                        raise
                    stream.seek(0)
            return pickle.load(stream)
    raise ValueError(_t('data_load_file_payload_unsupported_data_file_type', p0=suffix))


def read_wfdb_record(record):
    """Decode one local WFDB format-16 record using its header gain and baseline."""
    import re
    if not isinstance(record, ZipMember):
        record = Path(record).expanduser().resolve()
    header = record.with_suffix('.hea')
    lines = [line for line in header.read_text(encoding='ascii').splitlines()
             if line.strip() and not line.startswith('#')]
    try:
        first = lines[0].split()
        count, rate, length = int(first[1]), float(first[2].split('/')[0]), int(first[3])
        if count <= 0 or length <= 0 or not np.isfinite(rate) or rate <= 0:
            raise ValueError()
    except (ValueError, IndexError):
        raise ValueError(_t('data_source_wfdb_format', path=header)) from None
    specs = [line.split() for line in lines[1:count + 1]]
    if len(specs) != count or any(len(row) < 5 or row[1] != '16' for row in specs) or len({row[0] for row in specs}) != 1:
        raise ValueError(_t('data_source_wfdb_format', path=header))
    name = specs[0][0]
    validate_relative_name(name)
    data = header.parent / name
    digital = np.frombuffer(data.read_bytes(), dtype='<i2')
    if digital.size != length * count:
        raise ValueError(_t('data_source_wfdb_length', path=data))
    digital = digital.reshape(length, count)
    gain, baseline, units = [], [], []
    for row in specs:
        calibration = re.fullmatch(r'([^(/]+)(?:\(([^)]+)\))?(?:/(.*))?', row[2])
        if calibration is None:
            raise ValueError(_t('data_source_wfdb_format', path=header))
        gain.append(float(calibration[1]))
        baseline.append(float(calibration[2]) if calibration[2] is not None else float(row[4]))
        units.append(calibration[3] or '')
    gain = np.asarray(gain, dtype=np.float32)
    baseline = np.asarray(baseline, dtype=np.float32)
    if not np.isfinite(gain).all() or np.any(gain == 0) or not np.isfinite(baseline).all():
        raise ValueError(_t('data_source_wfdb_format', path=header))
    signal = digital.astype(np.float32)
    signal -= baseline
    signal /= gain
    return {'x': signal, 'digital': digital,
            'metadata': {'sampling_rate': rate, 'channel_names': [row[-1] for row in specs],
                         'units': units, 'gain': gain.tolist(), 'baseline': baseline.tolist()}}


def align_sample_rows(reference_ids, frame, id_column):
    """Match a metadata table to unique source IDs without changing source order."""
    raw_ids = pd.Series(reference_ids)
    if raw_ids.isna().any():
        raise ValueError(_t('data_tensor_duplicate_ids'))
    ids = raw_ids.astype(str)
    target = frame[id_column].astype(str)
    if (ids.duplicated().any() or target.duplicated().any() or ids.str.strip().eq('').any()
            or target.str.strip().eq('').any() or frame[id_column].isna().any()):
        raise ValueError(_t('data_tensor_duplicate_ids'))
    if set(ids) != set(target):
        raise ValueError(_t('data_source_id_mismatch'))
    return frame.set_index(target, drop=False).loc[ids].reset_index(drop=True)


def _field(payload, name, aliases=()):
    if isinstance(payload, (np.ndarray, torch.Tensor)):
        return None
    for key in (name, *aliases):
        if key is not None and isinstance(payload, dict) and key in payload:
            return payload[key]
        if key is not None and hasattr(payload, key):
            return getattr(payload, key)
    return None

def _safe_child(root, name):
    path = (root / str(name)).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(_t('data_tensor_path_outside', path=name))
    return path





def _image(path, cfg):
    from PIL import Image, ImageOps
    with Image.open(path) as opened:
        if getattr(opened, 'n_frames', 1) != 1:
            raise ValueError(_t('data_tensor_multiframe', path=path))
        image = ImageOps.exif_transpose(opened)
        original_size = [image.height, image.width]
        mode = cfg.get('imageMode', 'RGB')
        if mode != 'preserve':
            image = image.convert(mode)
        size = cfg.get('imageSize')
        if size:
            image = image.resize((int(size[1]), int(size[0])), Image.Resampling.BILINEAR)
        values = np.asarray(image).copy()
    if cfg.get('imageScale') == 'unit' and values.dtype != np.uint8:
        raise ValueError(_t('data_tensor_unit_8bit'))
    if values.ndim == 2:
        values = values[None]
    elif values.ndim == 3:
        values = values.transpose(2, 0, 1)
    else:
        raise ValueError(_t('data_tensor_image_shape', path=path))
    return values, original_size

def _read_payload_source(payload, cfg, source):
    labels = ids = mask = None
    origin = original_sizes = source_names = source_metadata = source_values = None
    kind = cfg.get('sourceType', 'array')
    label_columns = cfg.get('labelColumns') or [cfg.get('labelName', 'target')]
    label_file = cfg.get('labelFile')
    features = cfg.get('featureColumns')
    if isinstance(payload, pd.DataFrame):
        if any(k not in payload for k in label_columns):
            raise ValueError(_t('data_tensor_manifest_columns'))
        id_column = cfg.get('idColumn')
        ids = payload[id_column].astype(str).tolist() if id_column else None
        features = features or [k for k in payload if k not in label_columns and k != id_column]
        labels = payload[label_columns].to_numpy() if len(label_columns) > 1 else payload[label_columns[0]].to_numpy()
        values = payload[features].to_numpy()
        return source, kind, values, labels, ids, mask, origin, original_sizes, source_names, source_metadata, source_values, features, label_columns
    if isinstance(payload, dict):
        source_metadata = payload.get('metadata', {})
        source_names = source_metadata.get('label_names')
        source_values = source_metadata.get('label_values')
        features = features or source_metadata.get('feature_names')
    elif hasattr(payload, 'label_mapping'):
        mapping = payload.label_mapping
        if sorted(mapping) == list(range(len(mapping))):
            source_names = [str(mapping[i]) for i in range(len(mapping))]
            source_values = [mapping[i].item() if isinstance(mapping[i], np.generic) else mapping[i] for i in range(len(mapping))]
        features = features or list(getattr(payload, 'featureNames', []))
    values = _field(payload, cfg.get('featureField', 'x'), ('X', 'features', 'data'))
    if values is None and isinstance(payload, (np.ndarray, torch.Tensor)):
        values = payload
    if isinstance(payload, list) and payload and all(isinstance(row, dict) for row in payload):
        values = [row[cfg.get('featureField', 'x')] for row in payload]
        labels = [row[cfg.get('labelField', 'y')] for row in payload]
        id_field = cfg.get('idField', 'sample_id')
        if all(id_field in row for row in payload):
            ids = [row[id_field] for row in payload]
        mask_field = cfg.get('maskField', 'mask')
        if all(mask_field in row for row in payload):
            mask = [row[mask_field] for row in payload]
    elif isinstance(payload, (tuple, list)) and len(payload) == 2:
        values, labels = payload
    else:
        labels = _field(payload, cfg.get('labelField', 'y'), ('Y', 'labels', 'target'))
    if not isinstance(payload, list):
        ids = _field(payload, cfg.get('idField', 'sample_id'), ('sample_ids', 'global_ids'))
        mask = _field(payload, cfg.get('maskField', 'mask'))
    if label_file:
        p = Path(label_file)
        if p.suffix.lower() in {'.csv', '.tsv', '.parquet'} or p.name.lower().endswith(('.csv.gz', '.tsv.gz')):
            frame = read_table(p)
            labels = frame[label_columns].to_numpy() if len(label_columns) > 1 else frame[label_columns[0]].to_numpy()
        else:
            loaded = read_source(p)
            labels = loaded if not isinstance(loaded, dict) else _field(loaded, cfg.get('labelField', 'y'))
    if cfg.get('inputLayout') in {'BDL', 'BHWC'}:
        values = np.asarray(values)
        values = values.transpose(0, 2, 1) if cfg['inputLayout'] == 'BDL' else values.transpose(0, 3, 1, 2)
    elif cfg.get('inputLayout') == 'BHW':
        values = np.asarray(values)[:, None]
    if cfg['inputFormat'] == 'BLD' and isinstance(source_metadata, dict) and 'sampling_rate' in source_metadata and np.asarray(values).ndim == 2:
        values = np.asarray(values)[None]
    return source, kind, values, labels, ids, mask, origin, original_sizes, source_names, source_metadata, source_values, features, label_columns


def _read_source(cfg):
    """Read one source without reordering its samples or fitting preprocessing."""
    source = Path(cfg['inputFile']).expanduser().resolve()
    if cfg.get('archiveMember'):
        with LocalArchive(source) as archive:
            payload = read_source(archive / cfg['archiveMember'])
        return _read_payload_source(payload, cfg, source)
    label_file = cfg.get('labelFile')
    labels = ids = mask = None
    origin = original_sizes = source_names = source_metadata = source_values = None
    kind = cfg.get('sourceType', 'array')
    label_name = cfg.get('labelName', 'target')
    label_columns = cfg.get('labelColumns') or [label_name]
    features = cfg.get('featureColumns')
    if source.is_dir():
        if kind not in {'images', 'sequences'}:
            raise ValueError(_t('data_tensor_directory_type'))
        if label_file:
            frame = read_table(label_file)
            file_column = cfg.get('fileColumn', 'file')
            if file_column not in frame or any(k not in frame for k in label_columns):
                raise ValueError(_t('data_tensor_manifest_columns'))
            names = frame[file_column].astype(str).tolist()
            labels = frame[label_columns].to_numpy() if len(label_columns) > 1 else frame[label_columns[0]].to_numpy()
        elif kind == 'images':
            pairs = [(p, p.parent.name) for p in sorted(source.glob('*/*'))
                     if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
            if not pairs:
                raise ValueError(_t('data_tensor_no_images'))
            names = [p.relative_to(source).as_posix() for p, _ in pairs]
            labels = [label for _, label in pairs]
        else:
            raise ValueError(_t('data_tensor_labels_required'))
        if len(set(names)) != len(names):
            raise ValueError(_t('data_tensor_duplicate_ids'))
        paths = [_safe_child(source, n) for n in names]
        if kind == 'images':
            decoded = [_image(p, cfg) for p in paths]
            values = [image for image, _size in decoded]
            original_sizes = [size for _image_values, size in decoded]
            del decoded
        else:
            values = []
            for p in paths:
                if p.suffix.lower() in {'.csv', '.tsv', '.parquet'}:
                    frame = read_table(p)
                    if features is None:
                        features = list(frame.columns)
                    value = frame[features].to_numpy()
                else:
                    loaded = read_source(p)
                    value = loaded if not isinstance(loaded, dict) else _field(loaded, cfg.get('featureField', 'x'))
                if value is None:
                    raise ValueError(_t('data_tensor_features_required'))
                value = np.asarray(value)
                if cfg.get('inputLayout', 'BLD') == 'BDL':
                    value = value.T
                if value.ndim != 2:
                    raise ValueError(_t('data_tensor_sequence_shape', path=p))
                values.append(value)
        ids, origin = names, names
    elif source.suffix.lower() in {'.csv', '.tsv', '.parquet'} or source.name.lower().endswith(('.csv.gz', '.tsv.gz')):
        frame = read_table(source)
        if any(k not in frame for k in label_columns):
            raise ValueError(_t('data_tensor_manifest_columns'))
        labels = frame[label_columns].to_numpy() if len(label_columns) > 1 else frame[label_columns[0]].to_numpy()
        id_column = cfg.get('idColumn')
        if id_column:
            ids = frame[id_column].astype(str).tolist()
        features = features or [k for k in frame if k not in label_columns and k != id_column]
        values = frame[features].to_numpy()
    else:
        return _read_payload_source(read_source(source), cfg, source)
    return source, kind, values, labels, ids, mask, origin, original_sizes, source_names, source_metadata, source_values, features, label_columns



# ==========================
# Feature and label preparation
# ==========================
def _prepare_features(values, labels, ids, mask, cfg, kind):
    """Validate axes, pad variable sequences and preserve aligned IDs and masks."""
    if values is None or labels is None:
        raise ValueError(_t('data_tensor_labels_required'))
    values = [torch.as_tensor(np.asarray(v), dtype=torch.float32) for v in values]
    if not values or len(values) != len(labels):
        raise ValueError(_t('data_tensor_count_mismatch'))
    rank = {'BF': 1, 'BLD': 2, 'BCHW': 3}[cfg['inputFormat']]
    if any(v.ndim != rank or any(d <= 0 for d in v.shape) for v in values):
        raise ValueError(_t('data_tensor_rank', format=cfg['inputFormat']))
    if any(not torch.isfinite(v).all() for v in values):
        raise ValueError(_t('data_tensor_nonfinite'))
    fixed = {tuple(v.shape) for v in values}
    if len(fixed) > 1:
        if cfg['inputFormat'] != 'BLD' or len({v.shape[-1] for v in values}) != 1:
            raise ValueError(_t('data_tensor_shapes_differ'))
        if mask is not None:
            raise ValueError(_t('data_tensor_variable_mask'))
        length = max(v.shape[0] for v in values)
        mask = torch.zeros((len(values), length), dtype=torch.bool)
        padded = torch.zeros((len(values), length, values[0].shape[-1]))
        for i, value in enumerate(values):
            padded[i, :len(value)] = value
            mask[i, :len(value)] = True
        values = padded
    else:
        values = torch.stack(values)
    if cfg.get('applyLog1p', False):
        from common.data_compute import log1p_nonnegative
        values = torch.as_tensor(log1p_nonnegative(values.numpy()))
    if kind == 'images' and cfg.get('imageScale', 'none') == 'unit':
        from common.data_compute import scale_tensor_values
        values = scale_tensor_values(values, 255.0)
    ids = list(range(len(values))) if ids is None else [str(i) for i in ids]
    if len(ids) != len(values) or len(set(ids)) != len(ids):
        raise ValueError(_t('data_tensor_duplicate_ids'))
    if mask is not None:
        mask = torch.as_tensor(mask)
        if cfg['inputFormat'] == 'BCHW' and mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        expected = values.shape if cfg['inputFormat'] == 'BF' else values.shape[:2] if cfg['inputFormat'] == 'BLD' else (values.shape[0], *values.shape[2:])
        if tuple(mask.shape) != tuple(expected) or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError(_t('data_tensor_mask_shape'))
        mask = mask.bool()
    return values, ids, mask


def prepare_arrays(x, y, input_format, *, input_layout=None, label_names=None,
                   sample_ids=None, mask=None, image_scale='none', apply_log1p=False,
                   metadata=None):
    """Convert caller-provided arrays using the same path as local source files."""
    cfg = {'inputFormat': input_format, 'inputLayout': input_layout or input_format,
           'labelNames': label_names, 'applyLog1p': apply_log1p}
    x = np.asarray(x) if not isinstance(x, (list, tuple)) else x
    if input_layout == 'BDL':
        x = np.asarray(x).transpose(0, 2, 1)
    elif input_layout == 'BHWC':
        x = np.asarray(x).transpose(0, 3, 1, 2)
    elif input_layout == 'BHW':
        x = np.asarray(x)[:, None]
    x, ids, mask = _prepare_features(x, y, sample_ids, mask, cfg, 'array')
    if image_scale == 'symmetric':
        from common.data_compute import image_tensor
        x = image_tensor(x.numpy())
    elif image_scale == 'unit':
        from common.data_compute import scale_tensor_values
        x = scale_tensor_values(x, 255.0)
    elif image_scale != 'none':
        raise ValueError(_t('data_tensor_choice', values='none, unit, symmetric'))
    y, names, original_values = _encode_sample_labels(y, cfg, None, None, [])
    result = {'x': x, 'y': y, 'sample_id': ids,
              'metadata': {**(metadata or {}), 'input_format': input_format,
                           'label_names': names, 'label_values': original_values}}
    if mask is not None:
        result['mask'] = mask
    return result


def processing_defaults(config):
    """Apply shared defaults while retaining explicit names, counts and seeds."""
    cfg = {'option': '1', 'excludeFile': None, 'modelType': 'cls', 'outputFileNum': 3, 'seed': 42, 'labelName': 'target',
           'outputDir': 'runs/data', **copy.deepcopy(config)}
    count = int(cfg['outputFileNum'])
    if not cfg.get('valScale'):
        cfg['valScale'] = [0.15] * max(0, count - 1)
    if not cfg.get('outputFileName') and count == 3:
        cfg['outputFileName'] = ['train', 'val', 'test']
    return cfg


def validate_split_indices(count, splits, *, complete=True):
    """Validate caller-supplied split positions, preserving their exact order."""
    result = {}
    for name, values in splits.items():
        raw = np.asarray(values)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(_t('data_source_split_indices'))
        idx = raw.astype(np.int64, copy=False)
        if not len(idx) or np.any(idx < 0) or np.any(idx >= count):
            raise ValueError(_t('data_source_split_indices'))
        result[name] = idx
    if not result:
        raise ValueError(_t('data_source_split_indices'))
    combined = np.concatenate(list(result.values()))
    if len(np.unique(combined)) != len(combined) or (complete and len(combined) != count):
        raise ValueError(_t('data_source_split_indices'))
    return result


def split_sample_indices(count, scales=(0.15, 0.15), *, seed=42, order=None, names=None):
    """Use the established sequential sample split without copying feature data."""
    names = list(names or (['train', 'val', 'test'] if len(scales) == 2
                           else [str(i) for i in range(len(scales) + 1)]))
    if len(names) != len(scales) + 1 or len(set(names)) != len(names):
        raise ValueError(_t('data_source_split_indices'))
    index = Dataset.__new__(Dataset)
    index.x, index.y = np.arange(count)[:, None], np.zeros(count)
    index.global_ids, index.isUsedIdx = np.arange(count), False
    if order is not None and sorted(order) != list(range(count)):
        raise ValueError(_t('data_tensor_index_permutation'))
    state = np.random.get_state()
    try:
        if seed is not None:
            np.random.seed(int(seed))
        selected = []
        for scale in scales:
            scale = .3 if scale is None else scale
            if not np.isfinite(scale):
                raise ValueError(_t('data_tensor_invalid_scale'))
            taken = max(1, int(len(index.y) * scale)) if scale < 1 else int(scale)
            if not np.isfinite(scale) or scale < 0 or (scale >= 1 and int(scale) != scale) or not 0 < taken < len(index.y):
                raise ValueError(_t('data_tensor_invalid_scale'))
            part, _ = index.splitForVal(scale, order)
            selected.append(part.global_ids)
        selected.insert(0, index.global_ids)
    finally:
        if seed is not None:
            np.random.set_state(state)
    return validate_split_indices(count, dict(zip(names, selected)))


def subset_samples(data, indices, *, sample_fields=None):
    """Slice aligned sample fields while retaining full feature/label metadata."""
    idx = np.asarray(indices, dtype=np.int64)
    if isinstance(data, dict):
        result = dict(data)
        fields = sample_fields or [k for k in ('x', 'y', 'sample_id', 'mask') if k in data]
        for key in fields:
            value = data[key]
            result[key] = [value[i] for i in idx] if isinstance(value, (list, tuple)) else value[idx]
    else:
        result = copy.copy(data)
        fields = sample_fields or ('x', 'y', 'global_ids')
        for key in fields:
            value = getattr(data, key)
            setattr(result, key, [value[i] for i in idx] if isinstance(value, (list, tuple)) else value[idx])
    return result


def save_dataset(data, path, *, input_format=None):
    """Validate and atomically export an existing dataset without reprocessing it."""
    path = Path(path)
    x, y = (data['x'], data['y']) if isinstance(data, dict) else (data.x, data.y)
    if len(x) != len(y) or not len(y):
        raise ValueError(_t('data_tensor_count_mismatch'))
    rank = {'BF': 2, 'BLD': 3, 'BCHW': 4}.get(input_format)
    if rank and x.ndim != rank:
        raise ValueError(_t('data_tensor_rank', format=input_format))
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        if isinstance(data, dict):
            torch.save(data, temporary)
        else:
            with open(temporary, 'wb') as stream:
                pickle.dump(data, stream)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def classification_label_mapping(dataset):
    """Return original class values after validating the matrix label indices."""
    labels = np.asarray(dataset.y)
    values = np.unique(labels)
    if labels.ndim != 1 or not len(values) or not np.array_equal(values, np.arange(len(values))):
        raise ValueError(_translate('matrix_data_label_indices_invalid', labels=values.tolist()))
    mapping = getattr(dataset, 'label_mapping', {})
    return {int(i): mapping.get(i, mapping.get(str(i), int(i))) for i in values}

def align_classification_labels(dataset, reference_mapping):
    """Use the training class order when separately converted splits omit classes."""
    reference = {int(i): value for i, value in reference_mapping.items()}
    labels = np.asarray(dataset.y)
    source = getattr(dataset, 'label_mapping', None)
    if source:
        source = {int(i): value for i, value in source.items()}
        inverse = {value: i for i, value in reference.items()}
        aligned = []
        for index in labels:
            original = source[int(index)]
            if original not in inverse:
                raise ValueError(_translate('matrix_data_unknown_label', label=original))
            aligned.append(inverse[original])
        dataset.y = np.asarray(aligned, dtype=np.int64)
        dataset.label_mapping = reference
    elif (labels.ndim != 1 or not np.isfinite(labels).all()
          or not np.equal(labels, np.floor(labels)).all()
          or np.any(labels < 0) or np.any(labels >= len(reference))):
        raise ValueError(_translate('matrix_data_label_indices_invalid', labels=np.unique(labels).tolist()))
    return dataset

def _encode_sample_labels(labels, cfg, source_names, source_values, label_columns):
    """Encode targets while retaining the full class order of an existing PT."""
    labels = np.asarray(labels)
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim == 2:
        if not np.isin(labels, (0, 1)).all():
            raise ValueError(_t('data_tensor_multilabel'))
        names = cfg.get('labelNames') or source_names or label_columns
        if len(names) != labels.shape[1]:
            names = [str(i) for i in range(labels.shape[1])]
        y = torch.tensor(labels.astype(np.float32))
        label_values = None
    elif labels.ndim == 1:
        if pd.isna(labels).any():
            raise ValueError(_t('data_tensor_labels_required'))
        names = cfg.get('labelNames') or source_names
        if labels.dtype.kind in 'biuf':
            classes = np.unique(labels)
            if not np.isfinite(classes).all():
                raise ValueError(_t('data_tensor_labels_required'))
            # Display names can accompany encoded integer targets; keep the
            # original full class order when re-splitting an existing PT.
            encoded = names and np.equal(labels, np.floor(labels)).all() and labels.min() >= 0 and labels.max() < len(names)
            if encoded:
                y = torch.tensor(labels.astype(np.int64))
                label_values = source_values or list(range(len(names)))
            else:
                if names and len(names) != len(classes):
                    raise ValueError(_t('data_tensor_unknown_label'))
                names = names or [str(v) for v in classes.tolist()]
                mapping = {v: i for i, v in enumerate(classes.tolist())}
                y = torch.tensor([mapping[v] for v in labels], dtype=torch.long)
                label_values = classes.tolist()
        else:
            names = names or sorted(set(map(str, labels.tolist())))
            mapping = {str(name): i for i, name in enumerate(names)}
            if any(str(v) not in mapping for v in labels):
                raise ValueError(_t('data_tensor_unknown_label'))
            y = torch.tensor([mapping[str(v)] for v in labels], dtype=torch.long)
            label_values = list(map(str, names))
    else:
        raise ValueError(_t('data_tensor_label_shape'))
    return y, names, label_values

def read_samples(cfg):
    """Decode a source, align its fields and return canonical features and labels.

    Source order, label order and the existing BF/BLD/BCHW preprocessing rules
    are preserved. Dataset splitting is performed separately on sample indices.
    """
    (source, kind, values, labels, ids, mask, origin, original_sizes, source_names, source_metadata, source_values, features, label_columns) = _read_source(cfg)
    values, ids, mask = _prepare_features(values, labels, ids, mask, cfg, kind)
    y, names, label_values = _encode_sample_labels(labels, cfg, source_names, source_values, label_columns)
    return values, y, ids, mask, {'label_names': list(map(str, names)), 'label_values': label_values, 'feature_names': list(features or []),
        'source_files': origin, 'original_image_sizes': original_sizes, 'source_metadata': source_metadata,
        'input_format': cfg['inputFormat'], 'source': relative_path(source),
        'image_size': cfg.get('imageSize'), 'image_mode': cfg.get('imageMode', 'RGB'),
        'image_scale': cfg.get('imageScale', 'none'), 'applyLog1p': cfg.get('applyLog1p', False)}



# ==========================
# PT loading, splitting and export
# ==========================
def load_dataset(path):
    """Read the established pickle object or a canonical BF tensor dataset."""
    payload = read_source(path)
    if hasattr(payload, 'x') and hasattr(payload, 'y'):
        return payload
    if not isinstance(payload, dict) or 'x' not in payload or 'y' not in payload:
        raise ValueError(_translate('data_tensor_matrix_fields'))
    x = np.asarray(payload['x'])
    y = np.asarray(payload['y'])
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError(_translate('data_tensor_matrix_shape'))
    data = Dataset.__new__(Dataset)
    meta = payload.get('metadata', {})
    names = meta.get('label_names') or [str(v) for v in np.unique(y)]
    data.x, data.y = x, y.astype(np.int64)
    data.global_ids = np.asarray(meta.get('source_indices', np.arange(len(y))), dtype=np.int64)
    data.isUsedIdx = False
    data.label_mapping = dict(enumerate(names))
    data.featureNames = meta.get('feature_names') or [str(i) for i in range(x.shape[1])]
    data.labelColName = meta.get('label_name', 'target')
    data.modelType, data.applyLog1p = 'cls', meta.get('applyLog1p', False)
    return data

def run_processing(config):
    from common.output_paths import resolve_output_directory, print_output_paths
    cfg = processing_defaults(config)
    cfg['inputFormat'] = str(cfg.get('inputFormat', '')).upper()
    if cfg['inputFormat'] not in {'BF', 'BLD', 'BCHW'} or cfg.get('sourceType', 'array') not in {'array', 'images', 'sequences'}:
        raise ValueError(_t('data_tensor_directory_type'))
    allowed = {'BF': {'BF'}, 'BLD': {'BLD', 'BDL'}, 'BCHW': {'BCHW', 'BHWC', 'BHW'}}
    if cfg.get('inputLayout') and cfg['inputLayout'] not in allowed[cfg['inputFormat']]:
        raise ValueError(_t('data_tensor_rank', format=cfg['inputFormat']))
    if cfg.get('excludeFile') or cfg.get('modelType', 'cls') != 'cls':
        raise ValueError(_t('data_tensor_classification_only'))
    count = int(cfg['outputFileNum'])
    if count < 1 or str(cfg['option']) not in {'1', '2'}:
        raise ValueError(_t('data_tensor_output_count'))
    values, y, ids, mask, metadata = read_samples(cfg)
    scales = InSplit(cfg['valScale'], True) if isinstance(cfg['valScale'], str) else list(cfg['valScale'])
    if len(scales) > count - 1:
        raise ValueError(_t('data_tensor_output_count'))
    scales += [0.15] * (count - 1 - len(scales))
    from common.datasets.dataset_cli import normalize_output_names_for_cli
    raw_names = InSplit(cfg['outputFileName']) if isinstance(cfg.get('outputFileName'), str) else list(cfg.get('outputFileName') or [])
    if any(not str(n).strip() or (Path(str(n).strip()).suffix and Path(str(n).strip()).suffix.lower() != '.pt') for n in raw_names):
        raise ValueError(_t('data_tensor_output_names'))
    if isinstance(cfg.get('outputFileName'), str):
        cfg['outputFileName'] = normalize_output_names_for_cli(cfg['outputFileName'])
    names = InSplit(cfg['outputFileName']) if isinstance(cfg.get('outputFileName'), str) else list(cfg.get('outputFileName') or [])
    if names and (len(names) != count or any(Path(str(n)).name != n or '/' in n or '\\' in n for n in names)):
        raise ValueError(_t('data_tensor_output_names'))
    outputs = [Path(p) for p in addOutputPath(names, count, Path(cfg['inputFile']).stem, cfg['outputDir'])]
    if len(set(p.resolve() for p in outputs)) != count:
        raise ValueError(_t('data_tensor_output_names'))
    root = outputs[0].parent.resolve()
    if any(p.parent.resolve() != root for p in outputs):
        raise ValueError(_t('data_tensor_output_names'))
    order = load_index_file(cfg['shuffleIdx']) if cfg.get('shuffleIdx') else None
    splits = split_sample_indices(len(y), scales, seed=cfg.get('seed'), order=order,
                                  names=[p.stem for p in outputs])
    payload = {'x': values, 'y': y, 'sample_id': ids, 'metadata': metadata}
    if mask is not None:
        payload['mask'] = mask
    root = resolve_output_directory(root, [p.name for p in outputs], stage='prepare')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.data_', dir=root) as temporary:
        for path in outputs:
            indices = splits[path.stem]
            part = subset_samples(payload, indices)
            part['metadata'] = {**metadata, 'label_name': cfg.get('labelName', 'target'),
                                'seed': cfg.get('seed'), 'source_indices': indices.tolist(),
                                'valScale': scales, 'split_order': [p.name for p in outputs]}
            save_dataset(part, Path(temporary) / path.name, input_format=cfg['inputFormat'])
        for path in outputs:
            os.replace(Path(temporary) / path.name, root / path.name)
    print_output_paths([root])
    return [root / p.name for p in outputs]

def parse_options(arguments):
    parser = argparse.ArgumentParser(add_help=False)
    aliases = {'inputFile':'-i', 'labelName':'-l', 'outputDir':'-od', 'outputFileName':'-o',
               'valScale':'-v', 'shuffleIdx':'-s', 'option':'-op'}
    for flag in ('inputFile', 'labelName', 'outputDir', 'outputFileName', 'valScale', 'shuffleIdx', 'option'):
        parser.add_argument(aliases[flag], '--' + flag)
    parser.add_argument('-num', '--outputFileNum', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('-log', '--applyLog1p', action='store_true', default=None)
    parser.add_argument('--no-inspect-features', action='store_true')
    return {k: v for k, v in vars(parser.parse_args(arguments)).items() if v is not None and k != 'no_inspect_features'}
