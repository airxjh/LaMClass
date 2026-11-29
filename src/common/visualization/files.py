#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Ordered checkpoint and rendered-frame discovery.

Responsibilities
----------------
- Index large file collections without loading every checkpoint at once.
- Track rendered outputs for replay and video generation.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Sequence
from pathlib import Path


class OrderedDirectoryFiles(Sequence):
    """Index filenames on disk and load only the current filename into Python.

    Process weights take precedence over other model metadata in mixed directories.
    Frame ordering uses numeric epochs without a fixed-width filename limit.
    The temporary index is removed when its context closes.
    """

    def __init__(self, directory, *, frame_prefix=None, interval=1):
        self.directory = Path(directory).resolve()
        self.frame_prefix = frame_prefix
        self.interval = max(1, int(interval))
        self._temporary = tempfile.TemporaryDirectory(prefix="umap_file_index_")
        self._connection = sqlite3.connect(str(Path(self._temporary.name) / "files.sqlite"))
        try:
            self._connection.execute("PRAGMA journal_mode=OFF")
            self._connection.execute("PRAGMA synchronous=OFF")
            self._connection.execute("PRAGMA temp_store=FILE")
            self._connection.execute("PRAGMA cache_size=-4096")
            self._connection.execute("CREATE TABLE files (name TEXT PRIMARY KEY, epoch INTEGER, process INTEGER)")
            self._connection.executemany("INSERT INTO files VALUES (?, ?, ?)", self._entries())
            self._connection.commit()
            self._connection.execute("CREATE INDEX epoch_order ON files (process, epoch, name)")
            self.model_count, process_count = self._connection.execute(
                "SELECT COUNT(*), COALESCE(SUM(process), 0) FROM files"
            ).fetchone()
            self._process_only = frame_prefix is None and process_count > 0
            self.count = process_count if self._process_only else self.model_count
            self._initial_count = int(frame_prefix is None and self._connection.execute(
                "SELECT COUNT(*) FROM files WHERE name='epoch_init.pt'"
            ).fetchone()[0] > 0)
            self._length = self._initial_count + (
                self.count - self._initial_count + self.interval - 1
            ) // self.interval
        except BaseException:
            self.close()
            raise

    def _entries(self):
        process_pattern = re.compile(r"(?:checkpoint_)?epoch_(\d+)\.pt")
        with os.scandir(self.directory) as entries:
            for entry in entries:
                name = entry.name
                if self.frame_prefix is None:
                    if Path(name).suffix.lower() not in {".pt", ".pth", ".ckpt"} or not entry.is_file():
                        continue
                    match = process_pattern.fullmatch(name)
                    if name == 'epoch_init.pt':
                        yield name, -1, 1
                    else:
                        yield name, int(match.group(1)) if match else None, int(match is not None)
                elif entry.is_dir() and (name in {'initial', 'best'} or re.fullmatch(r"epoch_(\d+)", name)):
                    from common.visualization.layout import umap_image_name
                    frame = Path(entry.path) / umap_image_name(self.frame_prefix)
                    if frame.is_file():
                        epoch = (-1 if name == 'initial' else None if name == 'best'
                                 else int(name.split('_', 1)[1]))
                        yield str(Path(name) / frame.name), epoch, 1
                elif name.startswith(self.frame_prefix) and name.endswith(".png") and entry.is_file():
                    suffix = name[len(self.frame_prefix):-4]
                    if suffix == "init":
                        yield name, -1, 1
                    elif "init" not in suffix:
                        yield name, int(suffix) if re.fullmatch(r"[-+]?\d+", suffix) else None, 1

    def __len__(self):
        return self._length

    def __iter__(self):
        if self.frame_prefix is not None:
            query = "SELECT name FROM files ORDER BY process, epoch IS NULL, epoch, name"
        elif self._process_only:
            query = "SELECT name FROM files WHERE process=1 ORDER BY epoch, name"
        else:
            query = "SELECT name FROM files ORDER BY name"
        cursor = self._connection.execute(query)
        try:
            process_index = 0
            for index, (name,) in enumerate(cursor):
                if self._initial_count:
                    if name == 'epoch_init.pt':
                        yield str(self.directory / name)
                        continue
                    index = process_index
                    process_index += 1
                if index % self.interval == 0:
                    yield str(self.directory / name)
        finally:
            if self._connection is not None:
                cursor.close()

    def __getitem__(self, index):
        if isinstance(index, slice):
            if index.step is not None and index.step < 0:
                return list(self)[index]
            return list(itertools.islice(iter(self), *index.indices(len(self))))
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return next(itertools.islice(iter(self), index, index + 1))

    def close(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class RenderedFiles(Sequence):
    """Keep result paths in a small spool instead of a million-element list."""

    def __init__(self):
        self._spool = tempfile.SpooledTemporaryFile(max_size=1024 * 1024, mode="w+t", encoding="utf-8")
        self._length = 0

    def append(self, path):
        self._spool.seek(0, os.SEEK_END)
        self._spool.write(json.dumps(path, ensure_ascii=False) + "\n")
        self._length += 1

    def __len__(self):
        return self._length

    def __iter__(self):
        self._spool.seek(0)
        for line in self._spool:
            yield json.loads(line)

    def __getitem__(self, index):
        if isinstance(index, slice):
            if index.step is not None and index.step < 0:
                return list(self)[index]
            return list(itertools.islice(iter(self), *index.indices(len(self))))
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return next(itertools.islice(iter(self), index, index + 1))

    def close(self):
        self._spool.close()
