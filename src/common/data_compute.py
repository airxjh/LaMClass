#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Device-aware numerical preprocessing.

Responsibilities
----------------
- Provide the processing-device context used by preparation routines.
- Apply shared log1p, value scaling and normalization operations.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import numpy as np
from common.cli_help import t as _t

_DEVICE = ContextVar('landmark_data_device', default=None)


def current_device():
    from common.execution_device import select_device
    value = _DEVICE.get()
    return value if value is not None else select_device('auto')


@contextmanager
def processing_device(requested=None):
    from common.execution_device import select_device
    value = current_device() if requested is None else select_device(requested)
    token = _DEVICE.set(value)
    try:
        yield value
    finally:
        _DEVICE.reset(token)


def log1p_nonnegative(values):
    device = current_device()
    if device.type == 'cpu':
        return np.log1p(np.maximum(values, 0))
    import torch
    # Preserve NumPy log1p's output dtype, including integer counts -> float64.
    dtype = np.log1p(np.zeros(1, dtype=values.dtype)).dtype
    result = np.empty(values.shape, dtype=dtype)
    flat_in, flat_out = values.reshape(-1), result.reshape(-1)
    torch_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
    for start in range(0, values.size, 1_048_576):
        stop = min(start + 1_048_576, values.size)
        tensor = torch.as_tensor(np.ascontiguousarray(flat_in[start:stop])).to(device=device, dtype=torch_dtype)
        flat_out[start:stop] = torch.log1p(tensor.clamp_min(0)).cpu().numpy()
    return result


def image_tensor(images):
    import torch
    tensor = torch.from_numpy(np.ascontiguousarray(images)).to(current_device()).float()
    return tensor.div_(127.5).sub_(1.0).cpu()


def normalize_inplace(values, mean, std):
    """Apply the saved train statistics; never fit statistics from Val/Test."""
    if current_device().type == 'cpu':
        values -= mean
        values /= std
        return values
    import torch
    device = current_device()
    mu = torch.as_tensor(np.ascontiguousarray(mean)).to(device)
    sigma = torch.as_tensor(np.ascontiguousarray(std)).to(device)
    rows = max(1, 1_048_576 // int(np.prod(values.shape[1:])))
    for start in range(0, len(values), rows):
        stop = min(start + rows, len(values))
        tensor = torch.from_numpy(np.ascontiguousarray(values[start:stop])).to(device)
        values[start:stop] = tensor.sub_(mu).div_(sigma).cpu().numpy()
    return values


def scale_tensor_values(values, divisor):
    """Scale portable CPU tensors in bounded chunks on the selected device."""
    device = current_device()
    if device.type == 'cpu':
        return values / divisor
    flat = values.reshape(-1)
    for start in range(0, flat.numel(), 1_048_576):
        stop = min(start + 1_048_576, flat.numel())
        flat[start:stop] = flat[start:stop].to(device).div(divisor).cpu()
    return values


def fit_channel_statistics(samples):
    """Fit channel statistics from training samples using float64 accumulation."""
    total = square = None
    count = 0
    for sample in samples:
        values = np.asarray(sample)
        if values.ndim != 2 or not np.isfinite(values).all():
            raise ValueError(_t('data_statistics_shape'))
        if total is None:
            total, square = np.zeros(values.shape[1], dtype=np.float64), np.zeros(values.shape[1], dtype=np.float64)
        if values.shape[1] != len(total):
            raise ValueError(_t('data_statistics_channels'))
        total += values.sum(axis=0, dtype=np.float64)
        square += np.square(values, dtype=np.float64).sum(axis=0)
        count += len(values)
    if not count:
        raise ValueError(_t('data_statistics_empty'))
    mean = total / count
    std = np.sqrt(np.maximum(square / count - np.square(mean), 0.0))
    if not np.isfinite(std).all() or np.any(std < 1e-8):
        raise ValueError(_t('data_statistics_std'))
    return mean, std
