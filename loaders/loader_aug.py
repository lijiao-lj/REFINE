"""Minimal clean-window and feature-only test loaders for M3T-HG V25."""
from __future__ import annotations

from typing import Union

import numpy as np
import torch

from .dataset import Dataset, Entity


class _WindowLoaderBase:
    def __len__(self):
        return self.n_idxs

    def __iter__(self):
        order = np.random.permutation(self.n_idxs) if self.shuffle else np.arange(self.n_idxs)
        for start in range(0, self.n_idxs, self.batch_size):
            idx = order[start:start + self.batch_size]
            if len(idx):
                yield self.__get_item__(idx.tolist())

    @staticmethod
    def _ensure_dataset(dataset):
        return Dataset([dataset], name=dataset.name) if isinstance(dataset, Entity) else dataset

    @staticmethod
    def _slice_or_pad(y: np.ndarray, start: int, window_size: int):
        segment = y[:, start:min(start + window_size, y.shape[1])]
        valid = int(segment.shape[1])
        if valid < window_size:
            if valid == 0:
                segment = np.zeros((y.shape[0], window_size), dtype=np.float32)
            else:
                segment = np.pad(segment, ((0, 0), (0, window_size - valid)), mode="edge")
        return segment.astype(np.float32), valid

    def _build_windows(self, dataset: Dataset):
        ys, names, starts, valids = [], [], [], []
        for entity in dataset.entities:
            y = np.asarray(entity.Y, dtype=np.float32)
            n_time = int(y.shape[1])
            if n_time <= self.window_size:
                start_list = [0]
            else:
                start_list = list(range(0, n_time - self.window_size + 1, self.window_step))
                final = n_time - self.window_size
                if start_list[-1] != final:
                    start_list.append(final)
            for start in start_list:
                seg, valid = self._slice_or_pad(y, start, self.window_size)
                ys.append(torch.tensor(seg, dtype=torch.float32))
                names.append(str(entity.name))
                starts.append(int(start))
                valids.append(valid)
        self.Y_windows = torch.stack(ys) if ys else torch.empty((0, 0, self.window_size), dtype=torch.float32)
        self.entity_names = names
        self.window_starts = torch.tensor(starts, dtype=torch.long) if starts else torch.empty((0,), dtype=torch.long)
        self.valid_lengths = torch.tensor(valids, dtype=torch.long) if valids else torch.empty((0,), dtype=torch.long)
        self.n_idxs = len(ys)

    def __get_item__(self, idx):
        ids = [int(i) for i in idx] if isinstance(idx, (list, tuple, np.ndarray)) else [int(idx)]
        return {
            "Y": self.Y_windows[ids],
            "entity_name": [self.entity_names[i] for i in ids],
            "window_start": self.window_starts[ids],
            "valid_length": self.valid_lengths[ids],
            "idx": ids,
        }


class Loader_aug(_WindowLoaderBase):
    """Normal-only loader. Synthetic anomalies are created inside the model."""
    def __init__(
        self, dataset: Union[Dataset, Entity], batch_size: int, window_size: int,
        window_step: int, shuffle: bool = True, verbose: bool = False, **kwargs,
    ):
        del kwargs, verbose
        self.dataset = self._ensure_dataset(dataset)
        self.batch_size = int(batch_size)
        self.window_size = int(window_size) if int(window_size) > 0 else int(self.dataset.total_time)
        self.window_step = max(1, int(window_step)) if int(window_size) > 0 else self.window_size
        self.shuffle = bool(shuffle)
        self._build_windows(self.dataset)


class FeatureTestLoader(_WindowLoaderBase):
    """Feature-only test loader; it never reads or emits ground-truth labels."""
    def __init__(
        self, dataset: Union[Dataset, Entity], batch_size: int, window_size: int,
        window_step: int, shuffle: bool = False, verbose: bool = False, **kwargs,
    ):
        del kwargs, verbose
        self.dataset = self._ensure_dataset(dataset)
        self.batch_size = int(batch_size)
        self.window_size = int(window_size)
        self.window_step = max(1, int(window_step))
        self.shuffle = bool(shuffle)
        self._build_windows(self.dataset)
