#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Execution-device selection.

Responsibilities
----------------
- Honor explicitly requested devices or apply the automatic fallback order.
- Check device availability and CPU-only implementation constraints.
"""

from common.cli_help import t as _project_message


def select_device(requested='auto', *, supports_accelerators=True):
    """Prefer CUDA/HIP, XPU, MPS, then CPU; preserve explicit manual choices.

    CPU-only implementations declare that capability rather than pretending to
    execute on a GPU. Runtime failures/OOM never cause a silent experiment retry.
    """
    import torch
    from common.cli_help import t as _t
    key = str(requested or 'auto').strip().lower()
    if not supports_accelerators:
        if key not in {'auto', 'cpu', 'cpu:0'}:
            raise ValueError(_project_message('project_check_003'))
        return torch.device('cpu')

    def available(kind):
        backend = getattr(torch.backends, 'mps', None) if kind == 'mps' else getattr(torch, kind, None)
        try:
            return backend is not None and bool(backend.is_available())
        except (RuntimeError, AssertionError, OSError):
            return False

    if key == 'auto':
        for kind, name in [('cuda', 'cuda:0'), ('xpu', 'xpu:0'), ('mps', 'mps')]:
            if available(kind):
                return torch.device(name)
        return torch.device('cpu')
    try:
        device = torch.device(key)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(_t('matrix_device_invalid').format(device=key)) from exc
    if device.type not in {'cpu', 'cuda', 'xpu', 'mps'}:
        raise ValueError(_t('matrix_device_invalid').format(device=key))
    if device.type != 'cpu' and not available(device.type):
        message = _t('matrix_device_' + device.type + '_unavailable')
        raise RuntimeError(message.format(device=key))
    if device.type in {'cuda', 'xpu'} and device.index is not None:
        count = getattr(torch, device.type).device_count()
        if device.index >= count:
            raise RuntimeError(_t('matrix_device_index_unavailable').format(device=key, count=count))
    return device
