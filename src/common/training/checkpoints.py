#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Process-checkpoint retention.

Responsibilities
----------------
- Track checkpoint files saved by the training engines.
- Apply configured retention without changing checkpoint contents.
"""

from __future__ import annotations

import heapq
import os
import re
from pathlib import Path
from common.cli_help import t as _t
from typing import Callable


class ProcessCheckpointRetention:
    """Track one task's saved epochs; zero retention means keep every file.

    Numeric epoch identifiers have no fixed digit limit. The initial directory
    scan runs once for a bounded policy, and subsequent saves cost O(log K).
    The discard callback removes both disk files and pending cached copies.
    """

    def __init__(self, directory: Path, prefix: str):
        self.directory = Path(directory).resolve()
        self.pattern = re.compile(re.escape(prefix) + r"(\d+)\.pt")
        self._heap: list[tuple[int, str]] = []
        self._names: set[str] = set()
        self._initialized = False

    def _add(self, name: str, epoch: int, keep: int,
             discard: Callable[[Path], None]) -> None:
        if name not in self._names:
            heapq.heappush(self._heap, (int(epoch), name))
            self._names.add(name)
        while len(self._names) > keep:
            _, oldest = self._heap[0]
            discard(self.directory / oldest)
            heapq.heappop(self._heap)
            self._names.remove(oldest)

    def record(self, path: Path, epoch: int, keep: int,
               discard: Callable[[Path], None]) -> None:
        if keep < 0:
            raise ValueError(_t('terminal_checkpoint_retention_must_be_nonnegative_236d6051'))
        if keep == 0:
            self._heap.clear()
            self._names.clear()
            self._initialized = False
            return
        if not self._initialized:
            if self.directory.is_dir():
                with os.scandir(self.directory) as entries:
                    for entry in entries:
                        match = self.pattern.fullmatch(entry.name)
                        if match and entry.is_file():
                            self._add(entry.name, int(match.group(1)), keep, discard)
            self._initialized = True
        self._add(Path(path).name, epoch, keep, discard)
